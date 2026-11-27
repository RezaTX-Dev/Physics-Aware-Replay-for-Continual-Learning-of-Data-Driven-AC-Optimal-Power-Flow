
import argparse, copy, csv, math, os, pickle, sys, time, zlib, warnings, datetime
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import scipy

warnings.filterwarnings("ignore")

# =====================================================================================
#  >>>>>>>>>>>>>>>>>>>>>  CHANGE ONLY THESE VARIABLES  <<<<<<<<<<<<<<<<<<<<<
# =====================================================================================
N_DATA     = 1500
EPOCHS     = 200
N_SEEDS    = 3
MEM_BUDGET = 500
MEM_SIZES  = (100, 500, 2000)
PROJ_STEPS = 6              # inference-time projection iterations on (Vm, Va)
PROJ_LR    = 0.05           # LARGEST trial step (L2 norm of the per-row (Vm,Va) update)
PROJ_BACKTRACK = 10         # trial steps PROJ_LR * 0.5**k, k = 0..PROJ_BACKTRACK-1 (best one per row wins)
SOLVER_MAX_BUSES = 200      # SLSQP reference is skipped above this size (dense Jacobians, takes forever)
# =====================================================================================

PYG_ROOT = "data_pyg"
# NOTE on case300:
#   torch_geometric.datasets.OPFDataset ships pglib_opf_case14/30/57/118_ieee, case500_goc,
#   case2000_goc, ... but NOT pglib_opf_case300_ieee.  do_data() therefore tries every name in the
#   candidate list and uses the first one that loads (case500_goc for the 5th system).  The name that
#   was really used is stored with the dataset and printed in Table 1.
CASES = {   # each entry is a list of candidates, tried in order
    "case14":  ["pglib_opf_case14_ieee"],
    "case30":  ["pglib_opf_case30_ieee"],
    "case57":  ["pglib_opf_case57_ieee"],
    "case118": ["pglib_opf_case118_ieee"],
    "case300": ["pglib_opf_case300_ieee", "pglib_opf_case500_goc"],   # 300 is not shipped by PyG -> 500 fallback
}
# Ascending bus order, exactly as requested by the user
SYSTEMS = ["case14", "case30", "case57", "case118", "case300"]
COST_PG_SCALE = 1.0
BUS_X = dict(type=1, vmin=2, vmax=3)
GEN_X = dict(p_a=2, p_b=3, q_a=5, q_b=6, c2=8, c1=9, c0=10)
LOAD_X = dict(pd=0, qd=1)
SHUNT_X = dict(bs=0, gs=1)
AC_X = dict(b_fr=2, b_to=3, r=4, x=5, rate=6)
TR_X = dict(r=2, x=3, rate=4, tap=7, shift=8, b_fr=9, b_to=10)

T_STAGES = 5
SPLIT = (0.70, 0.15, 0.15)
HIDDEN = (256, 256, 128)
BATCH_SIZE, LR, PATIENCE = 256, 1e-3, 30
FULL_FROM_SCRATCH = True
A_ERR, A_CON, A_DIV = 0.35, 0.35, 0.30
SEL_ALPHA = 0.50
CON_EPS = 1e-3
EPS_G, EPS_H = 5e-2, 1e-2
EPS_G_STRICT, EPS_H_STRICT = 1e-2, 2e-3
EVAL_FEAS_ON = "all"
RUN_SOLVER, N_SOLVER_SAMPLES, SOLVER_MAXITER, SOLVER_FTOL, SOLVER_FEAS_TOL = True, 3, 200, 1e-6, 1e-4
LAT_WARMUP, LAT_RUNS = 20, 100
DATA_DIR, RES_DIR = "data_cl", "results_cl"
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STRATS = ["static", "ft", "full", "rand", "sel", "phys"]
LABEL = {"static": "Static initial model", "ft": "Naive fine-tuning", "full": "Full retraining",
         "rand": "Random replay", "sel": "Phys. selection only (ablation)",
         "phys": "Physics-aware replay (proposed)"}

def stable_seed(*p): return zlib.crc32("|".join(str(x) for x in p).encode()) % (2 ** 31)
def tick():
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    return time.perf_counter()

# =====================================================================================
#  DATA
# =====================================================================================
def _agg(idx, val, n):
    o = torch.zeros(n); o.index_add_(0, idx, val); return o

def extract(d):
    N = d["bus"].x.shape[0]; bx, by = d["bus"].x.float(), d["bus"].y.float()
    vc = int((by.mean(0) - 1).abs().argmin()); ac = 1 - vc
    va = by[:, ac]
    if va.abs().max() > 2 * math.pi: va = va * math.pi / 180
    o = dict(N=N, btype=bx[:, BUS_X["type"]].long(), vmin=bx[:, BUS_X["vmin"]], vmax=bx[:, BUS_X["vmax"]], vm_ref=by[:, vc], va_ref=va)
    gx, gy = d["generator"].x.float(), d["generator"].y.float()
    ei = d["generator", "generator_link", "bus"].edge_index
    gbus = torch.zeros(gx.shape[0], dtype=torch.long); gbus[ei[0]] = ei[1]
    pa, pb, qa, qb = (gx[:, GEN_X[k]] for k in ("p_a", "p_b", "q_a", "q_b"))
    o.update(gbus=gbus, gmask=torch.ones(gx.shape[0]), pg_ref=gy[:, 0], qg_ref=gy[:, 1],
             pmin=torch.minimum(pa, pb), pmax=torch.maximum(pa, pb), qmin=torch.minimum(qa, qb), qmax=torch.maximum(qa, qb),
             **{k: gx[:, GEN_X[k]] for k in ("c2", "c1", "c0")})
    pd_, qd_ = torch.zeros(N), torch.zeros(N)
    if "load" in d.node_types:
        ei = d["load", "load_link", "bus"].edge_index; lx = d["load"].x.float()
        pd_ = _agg(ei[1], lx[ei[0], LOAD_X["pd"]], N); qd_ = _agg(ei[1], lx[ei[0], LOAD_X["qd"]], N)
    gs_, bs_ = torch.zeros(N), torch.zeros(N)
    if "shunt" in d.node_types and d["shunt"].num_nodes > 0:
        ei = d["shunt", "shunt_link", "bus"].edge_index; sx = d["shunt"].x.float()
        gs_ = _agg(ei[1], sx[ei[0], SHUNT_X["gs"]], N); bs_ = _agg(ei[1], sx[ei[0], SHUNT_X["bs"]], N)
    o.update(pd=pd_, qd=qd_, gs=gs_, bs=bs_)
    parts = []
    for key, ix, is_tr in ((("bus", "ac_line", "bus"), AC_X, False), (("bus", "transformer", "bus"), TR_X, True)):
        if key not in d.edge_types: continue
        e = d[key]; a = e.edge_attr.float(); f, t = e.edge_index; n = f.shape[0]
        rate = a[:, ix["rate"]].clone(); rate[(rate <= 0) | ~torch.isfinite(rate)] = 1e9
        tau = a[:, ix["tap"]].clone() if is_tr else torch.ones(n); tau[tau == 0] = 1.0
        sh = a[:, ix["shift"]] if is_tr else torch.zeros(n)
        if is_tr and sh.abs().max() > 2 * math.pi: sh = sh * math.pi / 180
        parts.append(dict(br_fr=f, br_to=t, br_r=a[:, ix["r"]], br_x=a[:, ix["x"]], br_bfr=a[:, ix["b_fr"]], br_bto=a[:, ix["b_to"]],
                          br_rate=rate, br_tau=tau, br_shift=sh))
    for k in parts[0]: o[k] = torch.cat([p[k] for p in parts])
    o["bmask"] = torch.ones(o["br_fr"].shape[0])
    return o

def collate(raws, Gmax=None, Emax=None):
    B = len(raws)
    Gmax = max(Gmax or 0, max(len(r["gbus"]) for r in raws)); Emax = max(Emax or 0, max(len(r["br_fr"]) for r in raws))
    def stack(k, L, pad=0.0, dt=torch.float32):
        out = torch.full((B, L), pad, dtype=dt)
        for i, r in enumerate(raws): out[i, :len(r[k])] = r[k]
        return out
    b = {k: torch.stack([r[k] for r in raws]) for k in ["btype", "vmin", "vmax", "vm_ref", "va_ref", "pd", "qd", "gs", "bs"]}
    for k in ["pmin", "pmax", "qmin", "qmax", "c2", "c1", "c0", "pg_ref", "qg_ref", "gmask"]: b[k] = stack(k, Gmax)
    b["gbus"] = stack("gbus", Gmax, 0, torch.long)
    for k, p in [("br_r", 0.), ("br_x", 1.), ("br_bfr", 0.), ("br_bto", 0.), ("br_tau", 1.), ("br_shift", 0.), ("br_rate", 1e9), ("bmask", 0.)]:
        b[k] = stack(k, Emax, p)
    b["br_fr"] = stack("br_fr", Emax, 0, torch.long); b["br_to"] = stack("br_to", Emax, 0, torch.long)
    b["slack"] = (b["btype"] == 3).float().argmax(1)
    b["va_ref"] = b["va_ref"] - b["va_ref"].gather(1, b["slack"][:, None])
    b["Gmax"], b["Emax"] = Gmax, Emax
    return refresh(b)

def set_admittances(b):
    m, tau = b["bmask"], b["br_tau"]
    ys = m / (b["br_r"] + 1j * b["br_x"]); tap = tau * torch.exp(1j * b["br_shift"])
    b["yff"] = (ys + 1j * b["br_bfr"] * m) / tau ** 2; b["yft"] = -ys / torch.conj(tap)
    b["ytf"] = -ys / tap; b["ytt"] = ys + 1j * b["br_bto"] * m

def refresh(b):
    set_admittances(b)
    b["cbase"] = (b["c2"] * (COST_PG_SCALE * b["pmax"]) ** 2 + b["c1"] * COST_PG_SCALE * b["pmax"] + b["c0"]).mul(b["gmask"]).sum(1).clamp_min(1e-6)
    return b

def to_dev(b): return {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in b.items()}
def sub(b, i): return {k: (v[i] if torch.is_tensor(v) else v) for k, v in b.items()}
def data_path(system, n): return f"{DATA_DIR}/{system}_N{n}.pt"

def do_data(system, n, force=False):
    os.makedirs(DATA_DIR, exist_ok=True); path = data_path(system, n)
    if os.path.exists(path) and not force: print(f"  cached dataset {path}"); return
    try: from torch_geometric.datasets import OPFDataset
    except ImportError: raise SystemExit("pip install torch_geometric")
    t0 = time.time(); ds, used, last = None, None, None
    for name in CASES[system]:
        print(f"  loading {name} (downloaded automatically on first use) ...")
        try:
            ds = OPFDataset(root=PYG_ROOT, case_name=name, split="train", num_groups=1, topological_perturbations=False)
            used = name; break
        except Exception as e:
            last = e; print(f"  could not load {name}: {type(e).__name__}: {str(e)[:120]}")
    if ds is None: raise last
    if used != CASES[system][0]: print(f"  NOTE: {system} uses the fallback case {used}")
    n = min(n, len(ds)); b = collate([extract(ds[i]) for i in range(n)])
    torch.save(dict(b=b, case_name=used), path); print(f"  {n} samples cached ({time.time()-t0:.0f}s)")

# =====================================================================================
#  PHYSICS + inference-time safe projection
# =====================================================================================
def physics(Pg, Qg, Vm, Va, b):
    fr, to = b["br_fr"], b["br_to"]
    Uf = torch.polar(Vm.gather(1, fr), Va.gather(1, fr)); Ut = torch.polar(Vm.gather(1, to), Va.gather(1, to)); cd = Uf.dtype
    If = b["yff"].to(cd) * Uf + b["yft"].to(cd) * Ut; It = b["ytf"].to(cd) * Uf + b["ytt"].to(cd) * Ut
    Sf, St = Uf * If.conj(), Ut * It.conj(); z = torch.zeros_like(Vm)
    Pbr = z.scatter_add(1, fr, Sf.real).scatter_add(1, to, St.real); Qbr = z.scatter_add(1, fr, Sf.imag).scatter_add(1, to, St.imag)
    Pgb = z.scatter_add(1, b["gbus"], Pg * b["gmask"]); Qgb = z.scatter_add(1, b["gbus"], Qg * b["gmask"])
    rP = Pgb - b["pd"] - b["gs"] * Vm ** 2 - Pbr; rQ = Qgb - b["qd"] + b["bs"] * Vm ** 2 - Qbr
    mag = lambda S_: torch.sqrt(S_.real ** 2 + S_.imag ** 2 + 1e-12)
    return rP, rQ, mag(Sf), mag(St)

def _balance_pen(Pg, Qg, Vm, Va, b):
    rP, rQ, _, _ = physics(Pg, Qg, Vm, Va, b)
    return (rP ** 2).sum(1) + (rQ ** 2).sum(1)

def project_physics(Pg, Qg, Vm, Va, b, steps=PROJ_STEPS, lr=PROJ_LR):
    """
    SAFE inference-time projection of (Vm, Va) onto the power-balance manifold (Pg, Qg stay fixed):
      * per-row normalised gradient direction of the squared balance residual,
      * per-row BACKTRACKING line search over steps lr * 0.5**k  (the old fixed step lr=0.05 was far larger than
        the Vm/Va prediction error, so every step increased the residual and the fallback silently discarded it),
      * Vm clamped to [vmin, vmax], Va clamped to [-pi, pi],
      * a trial step is accepted for a row ONLY if it lowers that row's residual -> never worse than the raw prediction.
    """
    vmin, vmax = b["vmin"], b["vmax"]
    Pg, Qg = Pg.detach(), Qg.detach()
    Vm_c, Va_c = Vm.detach().clone(), Va.detach().clone()
    with torch.no_grad(): pen_c = _balance_pen(Pg, Qg, Vm_c, Va_c, b)
    scales = [lr * 0.5 ** k for k in range(PROJ_BACKTRACK)]
    for _ in range(steps):
        with torch.enable_grad():
            vm = Vm_c.clone().requires_grad_(True); va = Va_c.clone().requires_grad_(True)
            pen = _balance_pen(Pg, Qg, vm, va, b)
            if not torch.isfinite(pen).all(): break
            gVm, gVa = torch.autograd.grad(pen.sum(), [vm, va], allow_unused=True)
        if gVm is None or gVa is None: break
        with torch.no_grad():
            gn = torch.sqrt((gVm ** 2).sum(1, keepdim=True) + (gVa ** 2).sum(1, keepdim=True)).clamp_min(1e-12)
            dVm, dVa = gVm / gn, gVa / gn
            bVm, bVa, bpen = Vm_c, Va_c, pen_c
            for sc in scales:
                Vm_t = (Vm_c - sc * dVm).clamp(vmin, vmax); Va_t = (Va_c - sc * dVa).clamp(-math.pi, math.pi)
                pen_t = _balance_pen(Pg, Qg, Vm_t, Va_t, b)
                ok = torch.isfinite(pen_t) & (pen_t < bpen)
                bVm = torch.where(ok[:, None], Vm_t, bVm); bVa = torch.where(ok[:, None], Va_t, bVa)
                bpen = torch.where(ok, pen_t, bpen)
            if bool((bpen >= pen_c).all()): break           # no row improved -> converged
            Vm_c, Va_c, pen_c = bVm, bVa, bpen
    return Vm_c.detach(), Va_c.detach()

def gen_cost(Pg, b):
    s = COST_PG_SCALE
    return (b["c2"] * (s * Pg) ** 2 + b["c1"] * s * Pg + b["c0"]).mul(b["gmask"]).sum(1)

@torch.no_grad()
def con_scores(b):
    Pg, Qg, Vm, Va = b["pg_ref"], b["qg_ref"], b["vm_ref"], b["va_ref"]; e = CON_EPS; gm = b["gmask"]; inv = lambda x: 1.0 / x.clamp_min(0.0).add(e)
    cv = (inv(Vm - b["vmin"]) + inv(b["vmax"] - Vm)).sum(1)
    cg = ((inv(Pg - b["pmin"]) + inv(b["pmax"] - Pg) + inv(Qg - b["qmin"]) + inv(b["qmax"] - Qg)) * gm).sum(1)
    _, _, Sf, St = physics(Pg, Qg, Vm, Va, b)
    cs = (inv(b["br_rate"] - torch.maximum(Sf, St)) * b["bmask"]).sum(1)
    return cv, cg, cs

# =====================================================================================
#  SEQUENTIAL STAGES
# =====================================================================================
def make_stages(b):
    L = b["pd"].sum(1); share = b["pd"] / L[:, None]
    dev = (share - share.mean(0, keepdim=True)).norm(dim=1)
    n = L.shape[0]; order = torch.argsort(L); q = lambda f: int(f * n)
    mid = order[q(.2):q(.6)]; mid = mid[torch.argsort(dev[mid])]; h = len(mid) // 2
    groups = [mid[:h], order[q(.6):q(.8)], mid[h:], order[q(.8):], order[:q(.2)]]
    m = min(len(g) for g in groups); rng = np.random.default_rng(SEED)
    return [rng.permutation(g.numpy())[:m] for g in groups], L, dev

def XY(b):
    return torch.cat([b["pd"], b["qd"]], 1), torch.cat([b["pg_ref"], b["qg_ref"], b["vm_ref"], b["va_ref"]], 1)

def load_system(system, n):
    z = torch.load(data_path(system, n), weights_only=False); b = z["b"]
    groups, L, dev = make_stages(b); stages = []
    for gi, g in enumerate(groups):
        g = np.random.default_rng(stable_seed(system, "split", gi)).permutation(g); k = len(g)
        a, c = int(SPLIT[0] * k), int((SPLIT[0] + SPLIT[1]) * k); st = SimpleNamespace(load=float(L[g].mean()), dev=float(dev[g].mean()))
        for nm, ix in zip(("tr", "va", "te"), (g[:a], g[a:c], g[c:])):
            bb = to_dev(sub(b, torch.tensor(ix, dtype=torch.long))); X, Y = XY(bb); setattr(st, nm, dict(b=bb, X=X, Y=Y))
        stages.append(st)
    tr0 = stages[0].tr; b0 = tr0["b"]
    # Scale floors.  Outputs that are (almost) constant in stage 1 (generators sitting at a limit, ...) used to get sd ~ 1e-4,
    # so in later stages their normalised targets exploded and dominated the MSE (visible as fine-tuning / full retraining being
    # WORSE than the static model on case118).  Floor = 2 % of the physical span (Va: 0.01 rad), inputs: 5 % of the mean magnitude.
    span = torch.cat([(b0["pmax"] - b0["pmin"]).mean(0), (b0["qmax"] - b0["qmin"]).mean(0), (b0["vmax"] - b0["vmin"]).mean(0),
                      torch.full((b0["pd"].shape[1],), 0.5, device=b0["pd"].device)])[None]
    mu_x = tr0["X"].mean(0, keepdim=True); sd_x = torch.maximum(tr0["X"].std(0, keepdim=True), 0.05 * mu_x.abs()).clamp_min(1e-4)
    mu_y = tr0["Y"].mean(0, keepdim=True); sd_y = torch.maximum(tr0["Y"].std(0, keepdim=True), 0.02 * span).clamp_min(1e-4)
    for st in stages:
        for nm in ("tr", "va", "te"):
            s_ = getattr(st, nm); s_["Xn"] = (s_["X"] - mu_x) / sd_x; s_["Yn"] = (s_["Y"] - mu_y) / sd_y
        st.cv, st.cg, st.cs = con_scores(st.tr["b"])
    N, G = b["pd"].shape[1], b["Gmax"]
    return SimpleNamespace(system=system, case_name=z.get("case_name", CASES[system][0]), N=N, G=G, E=b["Emax"], n=b["pd"].shape[0], stages=stages, din=2 * N, dout=2 * G + 2 * N,
                           mu_x=mu_x, sd_x=sd_x, mu_y=mu_y, sd_y=sd_y)

# =====================================================================================
#  MODEL / TRAINING
# =====================================================================================
class MLP(nn.Module):
    def __init__(s, din, dout, hidden=HIDDEN):
        super().__init__(); layers, i = [], din
        for h in hidden: layers += [nn.Linear(i, h), nn.ReLU()]; i = h
        layers.append(nn.Linear(i, dout)); s.net = nn.Sequential(*layers)
    def forward(s, x): return s.net(x)

def new_model(D, seed):
    torch.manual_seed(seed); return MLP(D.din, D.dout).to(DEVICE)

def fit(model, Xtr, Ytr, Xva, Yva, seed):
    torch.manual_seed(seed); opt = torch.optim.Adam(model.parameters(), lr=LR); n = Xtr.shape[0]
    best, bad, best_sd, ep = 1e30, 0, None, 0
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, BATCH_SIZE):
            ix = perm[i:i + BATCH_SIZE]; loss = F.mse_loss(model(Xtr[ix]), Ytr[ix]); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl = F.mse_loss(model(Xva), Yva).item()
        if not math.isfinite(vl): break
        if vl < best: best, bad, best_sd = vl, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= PATIENCE: break
    if best_sd is not None: model.load_state_dict(best_sd)
    return model.eval(), ep + 1

@torch.no_grad()
def batched(model, X, bs=4096):
    model.eval(); return torch.cat([model(X[i:i + bs]) for i in range(0, X.shape[0], bs)])

def predict(model, D, te, project=False):
    Y = batched(model, te["Xn"]) * D.sd_y + D.mu_y
    G, N = D.G, D.N; b = te["b"]
    Pg, Qg = Y[:, :G], Y[:, G:2 * G]
    Vm, Va = Y[:, 2 * G:2 * G + N], Y[:, 2 * G + N:]
    if project:
        Vm, Va = project_physics(Pg, Qg, Vm, Va, b)
    Va = Va - Va.gather(1, b["slack"][:, None])
    return Pg, Qg, Vm, Va

# =====================================================================================
#  REPLAY MEMORY
# =====================================================================================
def stage_buf(st):
    return dict(X=st.tr["Xn"], Y=st.tr["Yn"], b=st.tr["b"], cv=st.cv, cg=st.cg, cs=st.cs)

def _take_b(b, idx, nx):
    out = {}
    for kk, vv in b.items():
        out[kk] = vv[idx] if (torch.is_tensor(vv) and vv.dim() >= 1 and vv.shape[0] == nx) else vv
    return out

def take(buf, idx):
    nx = buf["X"].shape[0]
    return {k: (_take_b(v, idx, nx) if k == "b" else v[idx]) for k, v in buf.items()}

def cat_buf(la, rb):
    nx = la["X"].shape[0]; out = {}
    for k in la:
        if k == "b":
            bb = {}
            for kk, vv in la["b"].items():
                bb[kk] = torch.cat([vv, rb["b"][kk]]) if (torch.is_tensor(vv) and vv.dim() >= 1 and vv.shape[0] == nx) else vv
            out[k] = bb
        else:
            out[k] = torch.cat([la[k], rb[k]])
    return out

def _rank(x):
    if x.numel() == 0: return x
    order = torch.argsort(x)
    r = torch.empty_like(x, dtype=torch.float)
    r[order] = torch.arange(x.numel(), device=x.device, dtype=torch.float) / max(x.numel() - 1, 1)
    return r

@torch.no_grad()
def phys_select_v2(model, prev, new, M, D, alpha=None):
    alpha = SEL_ALPHA if alpha is None else alpha
    pool = new if prev is None else cat_buf(prev, new)
    n = pool["X"].shape[0]; m = 0 if prev is None else prev["X"].shape[0]
    b = pool["b"]; G, N = D.G, D.N
    pred_n = batched(model, pool["X"]); err = ((pred_n - pool["Y"]) ** 2).sum(1)
    Y = pred_n * D.sd_y + D.mu_y
    Pg, Qg = Y[:, :G], Y[:, G:2 * G]; Vm, Va = Y[:, 2 * G:2 * G + N], Y[:, 2 * G + N:]
    rP, rQ, Sf, St = physics(Pg, Qg, Vm, Va, b)
    vV = (F.relu(b["vmin"] - Vm) ** 2 + F.relu(Vm - b["vmax"]) ** 2).sum(1)
    vG = ((F.relu(b["pmin"] - Pg) ** 2 + F.relu(Pg - b["pmax"]) ** 2 + F.relu(b["qmin"] - Qg) ** 2 + F.relu(Qg - b["qmax"]) ** 2) * b["gmask"]).sum(1)
    vS = ((F.relu(torch.maximum(Sf, St) - b["br_rate"]) ** 2) * b["bmask"]).sum(1)
    vBal = (rP ** 2).sum(1) + (rQ ** 2).sum(1); con = vV + vG + vS + vBal
    if m > 0:
        d = torch.cdist(pool["X"], prev["X"]); ar = torch.arange(m, device=DEVICE); d[ar, ar] = float("inf")
        div = d.min(1).values
    else:
        if n > 1:
            d = torch.cdist(pool["X"], pool["X"]); d.fill_diagonal_(float("inf")); div = d.min(1).values
        else:
            div = torch.zeros(n, device=DEVICE)
    score = A_ERR * _rank(err) + A_CON * _rank(con) + A_DIV * _rank(div)
    p = (score + alpha).clamp_min(1e-6)
    g = -torch.log(-torch.log(torch.rand(n, device=DEVICE).clamp_min(1e-10)))
    idx = torch.topk(torch.log(p) + g, min(M, n)).indices
    return take(pool, idx)

def rand_select(prev, new, M, seen_prior, gen):
    if prev is None: pool, w = new, torch.ones(new["X"].shape[0], device=DEVICE)
    else:
        pool = cat_buf(prev, new); m = prev["X"].shape[0]
        w = torch.cat([torch.full((m,), seen_prior / max(m, 1), device=DEVICE), torch.ones(new["X"].shape[0], device=DEVICE)])
    idx = torch.multinomial(w.cpu(), min(M, w.shape[0]), replacement=False, generator=gen).to(DEVICE)
    return take(pool, idx)

# =====================================================================================
#  EVALUATION
# =====================================================================================
@torch.no_grad()
def eval_all(model, D, project=False):
    out = []
    for st in D.stages:
        te = st.te; b = te["b"]
        Pg, Qg, Vm, Va = predict(model, D, te, project=project)
        gm = b["gmask"]; mse = lambda p, q: ((p - q) ** 2).mean(1)
        rP, rQ, Sf, St = physics(Pg, Qg, Vm, Va, b)
        Vg = torch.sqrt((rP ** 2).sum(1) + (rQ ** 2).sum(1))
        Vv = torch.sqrt((F.relu(b["vmin"] - Vm) ** 2 + F.relu(Vm - b["vmax"]) ** 2).sum(1))
        Vgn = torch.sqrt(((F.relu(b["pmin"] - Pg) ** 2 + F.relu(Pg - b["pmax"]) ** 2 + F.relu(b["qmin"] - Qg) ** 2 + F.relu(Qg - b["qmax"]) ** 2) * gm).sum(1))
        Vs = torch.sqrt(((F.relu(torch.maximum(Sf, St) - b["br_rate"]) * b["bmask"]) ** 2).sum(1))
        Vh = torch.sqrt(Vv ** 2 + Vgn ** 2 + Vs ** 2)
        Jh, Js = gen_cost(Pg, b), gen_cost(b["pg_ref"], b); rel = (Jh - Js) / (Js.abs() + 1e-9)
        o = dict(mseP=mse(Pg, b["pg_ref"]), mseQ=mse(Qg, b["qg_ref"]), mseV=mse(Vm, b["vm_ref"]), mseA=mse(Va, b["va_ref"]),
                 Vg=Vg, Vv=Vv, Vgn=Vgn, Vs=Vs, Vh=Vh, rel=rel, absg=Jh - Js, cr=Jh / Js.clamp_min(1e-9))
        out.append({k: v.float().cpu().numpy() for k, v in o.items()})
    return out

def summ(fin, which=None):
    parts = fin if (which or EVAL_FEAS_ON) == "all" else [fin[-1]]
    c = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return dict(rP=float(np.sqrt(c["mseP"].mean())), rQ=float(np.sqrt(c["mseQ"].mean())), rV=float(np.sqrt(c["mseV"].mean())), rA=float(np.sqrt(c["mseA"].mean())),
                Vg=float(c["Vg"].mean()), Vv=float(c["Vv"].mean()), Vgn=float(c["Vgn"].mean()), Vs=float(c["Vs"].mean()), Vh=float(c["Vh"].mean()),
                FR=100 * float(((c["Vg"] <= EPS_G) & (c["Vh"] <= EPS_H)).mean()), FRs=100 * float(((c["Vg"] <= EPS_G_STRICT) & (c["Vh"] <= EPS_H_STRICT)).mean()),
                OG=100 * float(c["rel"].mean()), OGa=100 * float(np.abs(c["rel"]).mean()), OGabs=float(np.abs(c["absg"]).mean()), CR=float(c["cr"].mean()),
                OGmax=100 * float(np.abs(c["rel"]).max()))

def rmseP_vec(ev): return np.array([math.sqrt(float(e["mseP"].mean())) for e in ev])

# =====================================================================================
#  ONE SEED -- sel and phys are ALIASED
# =====================================================================================
def get_m1(D, seed, cache):
    if seed in cache: return cache[seed]
    st = D.stages[0]; m = new_model(D, stable_seed("init", seed)); t0 = tick()
    m, _ = fit(m, st.tr["Xn"], st.tr["Yn"], st.va["Xn"], st.va["Yn"], stable_seed("stage1", seed))
    cache[seed] = (m, tick() - t0); return cache[seed]

def run_seed(D, seed, strategies, M, cache, verbose=False):
    T = len(D.stages); m1, t1 = get_m1(D, seed, cache)
    models = {s: copy.deepcopy(m1) for s in strategies}
    res = {s: dict(E=np.full((T, T), np.nan), upd=[], mem=[], train=t1, fin=None) for s in strategies}
    gen = torch.Generator().manual_seed(stable_seed("rand", seed, M))
    new0 = stage_buf(D.stages[0]); buf = {}; seen = new0["X"].shape[0]
    if "rand" in strategies: buf["rand"] = rand_select(None, new0, M, 0, gen)
    if "sel" in strategies:
        buf["sel"] = phys_select_v2(models["sel"], None, new0, M, D)
        if "phys" in strategies: models["phys"] = models["sel"]; buf["phys"] = buf["sel"]
    elif "phys" in strategies:
        buf["phys"] = phys_select_v2(models["phys"], None, new0, M, D)
    cum = [new0["X"].shape[0]]

    def record(t):
        for s in strategies:
            if s == "static":
                if t == 0:
                    ev = eval_all(models[s], D); res[s]["E"][:, 0] = rmseP_vec(ev); res[s]["fin"] = ev
                else:
                    res[s]["E"][:, t] = res[s]["E"][:, 0]
                res[s]["mem"].append(0); continue
            ev = eval_all(models[s], D, project=(s == "phys"))
            res[s]["E"][:, t] = rmseP_vec(ev)
            if t == T - 1: res[s]["fin"] = ev
            res[s]["mem"].append(0 if s == "ft" else (sum(cum[:t + 1]) if s == "full" else buf[s]["X"].shape[0]))
    record(0)

    for t in range(1, T):
        st = D.stages[t]; new = stage_buf(st); cum.append(new["X"].shape[0])
        for s in strategies:
            if s == "static": continue
            tc = tick()

            if s == "ft":
                models[s], _ = fit(models[s], st.tr["Xn"], st.tr["Yn"], st.va["Xn"], st.va["Yn"], stable_seed(s, seed, t))

            elif s == "full":
                Xtr = torch.cat([D.stages[i].tr["Xn"] for i in range(t + 1)]); Ytr = torch.cat([D.stages[i].tr["Yn"] for i in range(t + 1)])
                Xva = torch.cat([D.stages[i].va["Xn"] for i in range(t + 1)]); Yva = torch.cat([D.stages[i].va["Yn"] for i in range(t + 1)])
                base = new_model(D, stable_seed("full", seed, t)) if FULL_FROM_SCRATCH else models[s]
                models[s], _ = fit(base, Xtr, Ytr, Xva, Yva, stable_seed(s, seed, t))

            elif s == "rand":
                Xtr, Ytr = torch.cat([st.tr["Xn"], buf[s]["X"]]), torch.cat([st.tr["Yn"], buf[s]["Y"]])
                models[s], _ = fit(models[s], Xtr, Ytr, st.va["Xn"], st.va["Yn"], stable_seed(s, seed, t))
                buf[s] = rand_select(buf[s], new, M, seen, gen)

            elif s == "sel":
                Xtr, Ytr = torch.cat([st.tr["Xn"], buf["sel"]["X"]]), torch.cat([st.tr["Yn"], buf["sel"]["Y"]])
                models["sel"], _ = fit(models["sel"], Xtr, Ytr, st.va["Xn"], st.va["Yn"], stable_seed("replay", seed, t))
                buf["sel"] = phys_select_v2(models["sel"], buf["sel"], new, M, D)
                if "phys" in strategies: models["phys"] = models["sel"]; buf["phys"] = buf["sel"]

            elif s == "phys":
                if "sel" in strategies:
                    res[s]["upd"].append(res["sel"]["upd"][-1] if res["sel"]["upd"] else 0.0)
                    res[s]["train"] += res[s]["upd"][-1]; continue
                Xtr, Ytr = torch.cat([st.tr["Xn"], buf["phys"]["X"]]), torch.cat([st.tr["Yn"], buf["phys"]["Y"]])
                models["phys"], _ = fit(models["phys"], Xtr, Ytr, st.va["Xn"], st.va["Yn"], stable_seed("replay", seed, t))
                buf["phys"] = phys_select_v2(models["phys"], buf["phys"], new, M, D)

            res[s]["upd"].append(tick() - tc); res[s]["train"] += res[s]["upd"][-1]

        seen += new["X"].shape[0]; record(t)
        if verbose: print(f"      seed {seed} stage {t+1}/{T} done")
    return res, models

# =====================================================================================
#  SOLVER REFERENCE + latency
# =====================================================================================
def one(b, i):
    o = {}
    for k, v in b.items():
        if not torch.is_tensor(v): continue
        v = v[i:i + 1].cpu(); o[k] = v.to(torch.complex128) if v.is_complex() else (v.double() if v.is_floating_point() else v)
    return o

def flat_start(b1):
    N = b1["pd"].shape[1]
    return torch.cat([0.5 * (b1["pmin"][0] + b1["pmax"][0]), 0.5 * (b1["qmin"][0] + b1["qmax"][0]),
                      torch.clamp(torch.ones(N, dtype=torch.double), b1["vmin"][0], b1["vmax"][0]), torch.zeros(N, dtype=torch.double)]).numpy()

def solve_acopf(b1, z0):
    from scipy.optimize import minimize
    from torch.func import jacrev
    G, N, E = b1["pmin"].shape[1], b1["pd"].shape[1], b1["br_fr"].shape[1]
    fr, to, ar = b1["br_fr"][0], b1["br_to"][0], torch.arange(E)
    Yf = torch.zeros(E, N, dtype=torch.complex128); Yt = torch.zeros_like(Yf)
    Yf[ar, fr] += b1["yff"][0]; Yf[ar, to] += b1["yft"][0]; Yt[ar, fr] += b1["ytf"][0]; Yt[ar, to] += b1["ytt"][0]
    Cf, Ct = F.one_hot(fr, N).to(torch.complex128), F.one_hot(to, N).to(torch.complex128)
    Ybus = Cf.T @ Yf + Ct.T @ Yt + torch.diag(torch.complex(b1["gs"][0], b1["bs"][0]))
    Cg = F.one_hot(b1["gbus"][0], N).double().T * b1["gmask"][0]; pd_, qd_ = b1["pd"][0], b1["qd"][0]
    rate = b1["br_rate"][0]; fin = (rate < 1e8) & (b1["bmask"][0] > 0); c2, c1, cb, s = b1["c2"][0], b1["c1"][0], b1["cbase"][0], COST_PG_SCALE
    lo = torch.cat([b1["pmin"][0], b1["qmin"][0], b1["vmin"][0], torch.full((N,), -math.pi, dtype=torch.double)])
    hi = torch.cat([b1["pmax"][0], b1["qmax"][0], b1["vmax"][0], torch.full((N,), math.pi, dtype=torch.double)])
    sl = int(b1["slack"][0]) + 2 * G + N; lo[sl] = hi[sl] = 0.0
    def cons(z):
        Pg, Qg, Vm, Va = z[:G], z[G:2 * G], z[2 * G:2 * G + N], z[2 * G + N:]
        V = torch.polar(Vm, Va); Sb = V * (Ybus @ V).conj(); Wf = V[fr] * (Yf @ V).conj(); Wt = V[to] * (Yt @ V).conj()
        mg = lambda W: torch.sqrt(W.real ** 2 + W.imag ** 2 + 1e-12)
        return torch.cat([Cg @ Pg - pd_ - Sb.real, Cg @ Qg - qd_ - Sb.imag, 1 - mg(Wf)[fin] / rate[fin], 1 - mg(Wt)[fin] / rate[fin]])
    cache = {}
    def ev(zn):
        k = zn.tobytes()
        if cache.get("k") != k:
            z = torch.tensor(zn, dtype=torch.double)
            try: J = jacrev(cons)(z)
            except Exception: J = torch.autograd.functional.jacobian(cons, z)
            cache.update(k=k, c=cons(z).numpy(), J=J.numpy())
        return cache
    f = lambda zn: float((c2 * (s * torch.tensor(zn[:G])) ** 2 + c1 * s * torch.tensor(zn[:G])).sum() / cb)
    def g(zn):
        P = torch.tensor(zn[:G], requires_grad=True); (c2 * (s * P) ** 2 + c1 * s * P).sum().div(cb).backward()
        o = np.zeros_like(zn); o[:G] = P.grad.numpy(); return o
    ne = 2 * N
    cl = [dict(type="eq", fun=lambda z: ev(z)["c"][:ne], jac=lambda z: ev(z)["J"][:ne]),
          dict(type="ineq", fun=lambda z: ev(z)["c"][ne:], jac=lambda z: ev(z)["J"][ne:])]
    z0 = np.clip(z0, lo.numpy(), hi.numpy()); t = time.perf_counter()
    r = minimize(f, z0, jac=g, bounds=list(zip(lo.numpy(), hi.numpy())), constraints=cl, method="SLSQP", options=dict(maxiter=SOLVER_MAXITER, ftol=SOLVER_FTOL))
    dt = (time.perf_counter() - t) * 1e3; c = ev(r.x)["c"]
    viol = max(np.abs(c[:ne]).max(), np.maximum(-c[ne:], 0).max() if len(c) > ne else 0)
    return dict(nit=r.nit, time=dt, viol=viol, ok=viol < SOLVER_FEAS_TOL)

def solver_time(D):
    te = D.stages[0].te["b"]; n = min(N_SOLVER_SAMPLES, te["pd"].shape[0])
    r = [solve_acopf(one(te, i), flat_start(one(te, i))) for i in range(n)]
    return float(np.mean([x["time"] for x in r])), 100 * float(np.mean([x["ok"] for x in r]))

@torch.no_grad()
def latency(model, D, project=False):
    te = D.stages[0].te; x = te["Xn"][:1]; b1 = sub(te["b"], torch.tensor([0], device=DEVICE))
    G, N = D.G, D.N; model.eval()
    def _one():
        Y = model(x) * D.sd_y + D.mu_y
        if project:
            Pg, Qg = Y[:, :G], Y[:, G:2 * G]; Vm, Va = Y[:, 2 * G:2 * G + N], Y[:, 2 * G + N:]
            project_physics(Pg, Qg, Vm, Va, b1)
    for _ in range(LAT_WARMUP): _one()
    t = tick()
    for _ in range(LAT_RUNS): _one()
    return (tick() - t) / LAT_RUNS * 1e3

# =====================================================================================
#  EXPERIMENT DRIVER
# =====================================================================================
def run_system(D, n_seeds, solver):
    R = SimpleNamespace(system=D.system, case_name=D.case_name, N=D.N, G=D.G, E=D.E, n=D.n, M=MEM_BUDGET, params=None, solver=None, lat={},
                        res={s: [] for s in STRATS}, msz={},
                        stage_info=[(len(st.tr["X"]), len(st.va["X"]), len(st.te["X"]), st.load * 100, st.dev) for st in D.stages])
    cache = {}; mods0 = None
    for seed in range(n_seeds):
        print(f"  seed {seed}: main comparison (M={MEM_BUDGET})")
        r, mods = run_seed(D, seed, STRATS, MEM_BUDGET, cache, verbose=(seed == 0))
        for s in STRATS: R.res[s].append(r[s])
        if seed == 0: mods0 = mods
    R.params = int(sum(p.numel() for p in mods0["phys"].parameters()))
    for s in STRATS:
        R.lat[s] = latency(mods0[s], D, project=(s == "phys")) if s in mods0 else 0.0
    for M in MEM_SIZES:
        R.msz[M] = {"rand": [], "phys": []}
        for seed in range(n_seeds):
            if M == MEM_BUDGET:
                for s in ("rand", "phys"): R.msz[M][s].append(R.res[s][seed])
                continue
            print(f"  seed {seed}: memory-size study M={M}"); r, _ = run_seed(D, seed, ["rand", "phys"], M, cache)
            for s in ("rand", "phys"): R.msz[M][s].append(r[s])
    if solver and D.N > SOLVER_MAX_BUSES: print(f"  solver timing skipped ({D.N} buses > SOLVER_MAX_BUSES={SOLVER_MAX_BUSES})"); solver = False
    if solver:
        try: print("  reference AC-OPF solver timing (SLSQP) ..."); R.solver = solver_time(D)
        except Exception as e: print(f"  WARNING: solver timing skipped ({type(e).__name__}: {e})")
    return R

# =====================================================================================
#  TABLE UTILITIES
# =====================================================================================
OUT = []
def emit(s=""): print(s); OUT.append(s)

def S(vals, p=2, sci=False):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v: return "--"
    f = (lambda x: f"{x:.{p}e}") if sci else (lambda x: f"{x:.{p}f}")
    return f(np.mean(v)) if len(v) == 1 else f"{f(np.mean(v))} ({f(np.std(v))})"
def mean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]; return float(np.mean(v)) if v else float("nan")

def table(name, title, header, rows, note=None, left=(0,)):
    body = [[str(c) for c in r] for r in rows if not isinstance(r, str)]
    w = [max(len(h), *(len(r[i]) for r in body)) if body else len(h) for i, h in enumerate(header)]
    ln = lambda cells: "  ".join(c.ljust(w[i]) if i in left else c.rjust(w[i]) for i, c in enumerate(cells))
    emit(f"\n{title}"); emit(ln(header)); emit("-" * (sum(w) + 2 * (len(w) - 1)))
    for r in rows: emit(f"[{r}]" if isinstance(r, str) else ln([str(c) for c in r]))
    if note: emit(f"note: {note}")
    os.makedirs(RES_DIR, exist_ok=True)
    with open(f"{RES_DIR}/{name}.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(header); [wr.writerow(r) for r in body]

def sm(R, s, key, which=None, store=None):
    src = (store or R.res)[s]; return [summ(r["fin"], which)[key] for r in src]

def forg(r, T=T_STAGES):
    E = r["E"]; F_ = np.array([E[i, T - 1] - E[i, i] for i in range(T - 1)])
    return dict(F=F_, avg=float(F_.mean()), bwt=float(-F_.mean()), fmax=float(F_.max()), adapt=float(E[T - 1, T - 2] - E[T - 1, T - 1]))

# =====================================================================================
#  TABLES
# =====================================================================================
def tables_for(R):
    sysn = R.system; T = T_STAGES; pre = f"{sysn}_"; cname = getattr(R, "case_name", CASES[sysn][0])
    table(pre + "t1_config", f"Table 1 [{sysn}]. Experimental configuration", ["Item", "Value"],
          [["Test system", f"{sysn} ({cname}), {R.N} buses, {R.G} generators, {R.E} branch slots"],
           ["Data", "pre-solved pglib-opf scenarios (PyG OPFDataset)"],
           ["Stages T", T], ["Samples per stage (train/val/test)", "/".join(map(str, R.stage_info[0][:3]))],
           ["MLP", f"{R.params:,} params, hidden {HIDDEN}, ReLU, linear output"],
           ["Optimizer", f"Adam lr {LR:g}, batch {BATCH_SIZE}, patience {PATIENCE}, max epochs {EPOCHS}"],
           ["Replay budget M", R.M],
           ["Selection weights (err,con,div)", f"{A_ERR}, {A_CON}, {A_DIV}  | alpha {SEL_ALPHA}, rank-normalised, Gumbel top-k sampling"],
           ["Proposed method", f"physics-aware selection + plain-MSE training + inference-time projection on (Vm,Va): "
                               f"{PROJ_STEPS} steps, line search from {PROJ_LR} (x0.5, {PROJ_BACKTRACK} trials), clamped, accept-only-if-better per row"],
           ["Feasibility tolerances (eq, ineq)", f"standard {EPS_G:g}, {EPS_H:g} | strict {EPS_G_STRICT:g}, {EPS_H_STRICT:g}"],
           ["Feasibility evaluated on", "pooled test sets of all stages" if EVAL_FEAS_ON == "all" else "stage-5 test set"],
           ["Seeds", len(R.res["phys"])], ["Device", str(DEVICE)]], left=(0, 1))
    table(pre + "t0_stages", f"Table 0 [{sysn}]. Sequential-shift stages built from pre-solved scenarios",
          ["Stage", "Regime", "Train", "Val", "Test", "Mean load (MW)", "Spatial dev."],
          [[i + 1, nm, a, b_, c, f"{l:.1f}", f"{d:.4f}"] for i, ((a, b_, c, l, d), nm) in
           enumerate(zip(R.stage_info, ["nominal", "increased load", "redistributed demand", "stressed", "renewable-heavy (low net load)"]))])
    rows = []
    for s in STRATS:
        r = lambda k: S(sm(R, s, k, "current"), 2, True); rows.append([LABEL[s], r("rP"), r("rQ"), r("rV"), r("rA")])
    table(pre + "t2_accuracy", f"Table 2 [{sysn}]. Final-stage (stage 5) prediction accuracy on the current test set (p.u., mean (std))",
          ["Strategy", "RMSE_Pg", "RMSE_Qg", "RMSE_Vm", "RMSE_Va"], rows)
    rows = [[LABEL[s]] + [S([r["E"][t, t] for r in R.res[s]], 2, True) for t in range(T)] for s in STRATS]
    table(pre + "t3_evolution", f"Table 3 [{sysn}]. RMSE_Pg (p.u.) on the CURRENT stage after training through that stage",
          ["Strategy"] + [f"Stage {t+1}" for t in range(T)], rows,
          note="static row = stage-1 model evaluated on each stage's test set.")
    rows = [[LABEL[s]] + [S([forg(r)["F"][i] for r in R.res[s]], 2, True) for i in range(T - 1)] for s in STRATS if s != "static"]
    table(pre + "t4_forget_matrix", f"Table 4 [{sysn}]. Forgetting matrix F_(i,5) on RMSE_Pg (p.u.); negative = positive backward transfer",
          ["Strategy"] + [f"Stage {i+1}" for i in range(T - 1)], rows)
    rows = [[LABEL[s]] + [S([forg(r)[k] for r in R.res[s]], 2, True) for k in ("avg", "bwt", "fmax", "adapt")] for s in STRATS if s != "static"]
    table(pre + "t5_forget_summary", f"Table 5 [{sysn}]. Forgetting summary after stage 5 (RMSE_Pg, p.u.)",
          ["Strategy", "Avg forgetting", "BWT", "Worst-case F_max", "Adaptation A_5"], rows)
    rows = []
    for s in STRATS:
        g = lambda k, p=2, sci=True: S(sm(R, s, k), p, sci); rows.append([LABEL[s], g("Vg"), g("Vv"), g("Vgn"), g("Vs"), g("FR", 1, False), g("FRs", 1, False)])
    table(pre + "t6_feasibility", f"Table 6 [{sysn}]. Physical feasibility of predicted OPF solutions after stage 5 (violations p.u., rates %)",
          ["Strategy", "V_g", "V_h^v", "V_h^g", "V_h^s", "FR(%)", "FR strict(%)"], rows,
          note="V_g = L2 norm of power-balance residuals; V_h^* = L2 norm of positive violations; rates use the tolerances of Table 1.")
    rows = []
    for s in STRATS:
        g = lambda k, p=2, sci=False: S(sm(R, s, k), p, sci); rows.append([LABEL[s], g("OG", 2), g("OGa", 2), g("OGabs", 1), g("CR", 4), g("OGmax", 2)])
    table(pre + "t7_optimality", f"Table 7 [{sysn}]. Optimality consistency after stage 5",
          ["Strategy", "OG signed(%)", "|OG|(%)", "|OG_abs| ($/h)", "CR", "OG_max |.| (%)"], rows,
          note="signed gap can cancel when a surrogate under-serves load (negative OG); |OG| is the mean absolute gap.")
    sol = R.solver[0] if R.solver else None
    rows = [["AC-OPF solver (SLSQP ref.)", _f(sol, 1), "--", "1x", "--"] if sol else ["AC-OPF solver", "n/a", "--", "--", "--"]]
    for s in STRATS:
        up = [mean(r["upd"]) if r["upd"] else 0.0 for r in R.res[s]]; tot = [r["train"] for r in R.res[s]]
        rows.append([LABEL[s], _f(R.lat.get(s), 3), S(up, 1), f"{sol / R.lat[s]:.0f}x" if sol and R.lat.get(s) else "--", S(tot, 1)])
    table(pre + "t8_efficiency", f"Table 8 [{sysn}]. Computational comparison",
          ["Strategy", "T_inf (ms, batch 1)", "T_upd (s, stages 2-5)", "Speedup vs solver", "Total training (s)"], rows,
          note="T_inf includes the inference-time projection for the proposed method; T_upd is training only.")
    rows = [[LABEL[s]] + [S([r["mem"][t] for r in R.res[s]], 0) for t in range(T)] for s in STRATS]
    table(pre + "t9_memory", f"Table 9 [{sysn}]. Retained samples after each stage", ["Strategy"] + [f"Stage {t+1}" for t in range(T)], rows)
    rows = []
    for M in MEM_SIZES:
        for s in ("rand", "phys"):
            st_ = R.msz[M]; g = lambda k, p=2, sci=False, w=None: S(sm(R, s, k, w, store=st_), p, sci)
            rows.append([LABEL[s], M, g("rP", 2, True, "current"), g("rV", 2, True, "current"), g("Vh", 2, True), g("FR", 1), g("OGa", 2), S([forg(r)["avg"] for r in st_[s]], 2, True)])
    table(pre + "t10_memory_size", f"Table 10 [{sysn}]. Effect of replay-memory size",
          ["Replay method", "M", "RMSE_Pg", "RMSE_Vm", "V_h", "FR(%)", "|OG|(%)", "Avg forgetting"], rows,
          note="RMSE on the final-stage (stage 5) test set, as in Table 2; V_h, FR, |OG| pooled over all stage test sets, as in Tables 6-7.")
    comp = composite(R)
    rows = [[LABEL[s], _f(comp[s]["S"], 3), comp[s]["rank"]] for s in STRATS]
    table(pre + "t11_composite", f"Table 11 [{sysn}]. Composite score S (lower is better, equal weights, min-max over the strategies)",
          ["Strategy", "S", "Rank"], rows, note="metrics: final RMSE_Pg, avg forgetting (static = worst value), V_h, |OG|, update time, memory.")
    rows = [[LABEL[s], _e(comp[s]["v"][0]), _e(comp[s]["v"][1]), _e(comp[s]["v"][2]), _f(comp[s]["feas"], 1), _f(comp[s]["v"][3], 2),
             _f(comp[s]["v"][4], 1), _f(comp[s]["v"][5], 0), _f(comp[s]["S"], 3), comp[s]["rank"]] for s in STRATS]
    table(pre + "t12_comprehensive", f"Table 12 [{sysn}]. Comprehensive comparison after stage 5",
          ["Strategy", "RMSE_Pg", "Avg F", "V_h", "FR(%)", "|OG|(%)", "T_upd(s)", "Memory", "S", "Rank"], rows)
    claims = check_claims(R, comp)
    table(pre + "t13_claims", f"Table 13 [{sysn}]. Automatic check of the paper's qualitative claims against THIS run",
          ["#", "Claim", "Result"],
          [[i + 1, t, "PASS" if ok else "FAIL"] for i, (t, ok) in enumerate(claims)] + [["", "TOTAL", f"{sum(ok for _, ok in claims)}/{len(claims)}"]],
          note="FAIL is informative, not an error.", left=(0, 1))

def _f(x, p=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{p}f}"
def _e(x, p=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{p}e}"

def composite(R):
    v = {}
    for s in STRATS:
        v[s] = [mean(sm(R, s, "rP", "current")), mean([forg(r)["avg"] for r in R.res[s]]) if s != "static" else float("nan"),
                mean(sm(R, s, "Vh")), mean(sm(R, s, "OGa")),
                mean([mean(r["upd"]) if r["upd"] else 0.0 for r in R.res[s]]), mean([r["mem"][-1] for r in R.res[s]])]
    worst = np.nanmax([v[s][1] for s in STRATS]); v["static"][1] = worst
    arr = np.array([v[s] for s in STRATS], dtype=float)
    nz = (arr - arr.min(0)) / (arr.max(0) - arr.min(0) + 1e-12); sc = nz.mean(1)
    scr = np.round(sc, 6); rk = np.array([1 + int((scr < x).sum()) for x in scr])      # ties share a rank (was: arbitrary argsort order)
    return {s: dict(v=v[s], S=float(sc[i]), rank=int(rk[i]), feas=mean(sm(R, s, "FR"))) for i, s in enumerate(STRATS)}

def check_claims(R, comp):
    g = lambda s, k, w=None, st_=None: mean(sm(R, s, k, w, st_)); af = lambda s: mean([forg(r)["avg"] for r in R.res[s]]); C = []
    C.append(("Static model degrades: final RMSE_Pg > 3x its stage-1 RMSE", mean([r["E"][T_STAGES - 1, 0] / r["E"][0, 0] for r in R.res["static"]]) > 3))
    C.append(("Physics-aware replay beats naive fine-tuning on final RMSE_Pg", g("phys", "rP", "current") < g("ft", "rP", "current")))
    C.append(("Physics-aware replay beats random replay on final RMSE_Pg", g("phys", "rP", "current") < g("rand", "rP", "current")))
    C.append(("Physics-aware replay within 10 % of full retraining on all four RMSE groups", all(g("phys", k, "current") <= 1.10 * g("full", k, "current") for k in ("rP", "rQ", "rV", "rA"))))
    C.append(("Forgetting ordering: physics-aware < random < fine-tuning", af("phys") < af("rand") < af("ft")))
    C.append(("Physics-aware worst-case forgetting < random replay", mean([forg(r)["fmax"] for r in R.res["phys"]]) < mean([forg(r)["fmax"] for r in R.res["rand"]])))
    C.append(("Adaptation gain of physics-aware within 25 % of fine-tuning", abs(mean([forg(r)["adapt"] for r in R.res["phys"]]) - mean([forg(r)["adapt"] for r in R.res["ft"]])) <= 0.25 * abs(mean([forg(r)["adapt"] for r in R.res["ft"]]))))
    C.append(("Physics-aware feasibility rate >= random replay", g("phys", "FR") >= g("rand", "FR")))
    C.append(("Physics-aware strict feasibility rate >= random replay", g("phys", "FRs") >= g("rand", "FRs")))
    C.append(("Physics-aware inequality violation V_h < random replay", g("phys", "Vh") < g("rand", "Vh")))
    C.append(("Physics-aware power-balance residual V_g < random replay", g("phys", "Vg") < g("rand", "Vg")))
    C.append(("Physics-aware |OG| < random replay", g("phys", "OGa") < g("rand", "OGa")))
    C.append(("Physics-aware worst-case OG < random replay", g("phys", "OGmax") < g("rand", "OGmax")))
    C.append(("Physics-aware update time < full retraining", mean([mean(r["upd"]) for r in R.res["phys"]]) < mean([mean(r["upd"]) for r in R.res["full"]])))
    C.append(("Memory: full retraining stores >= 10x the replay budget at stage 5", mean([r["mem"][-1] for r in R.res["full"]]) >= 10 * R.M))
    C.append(("Ablation: physics projection preserves forgetting vs selection-only (shared model/buffer)", af("phys") <= af("sel") + 1e-6))
    if 100 in R.msz and 500 in R.msz:
        C.append(("Physics-aware at M=100 beats random at M=500 on RMSE_Pg", g("phys", "rP", "current", R.msz[100]) < g("rand", "rP", "current", R.msz[500])))
    if all(M in R.msz for M in (100, 500, 2000)):
        C.append(("Physics-aware beats random replay at every memory budget", all(g("phys", "rP", "current", R.msz[M]) < g("rand", "rP", "current", R.msz[M]) for M in MEM_SIZES)))
    C.append(("Physics-aware has the lowest composite score", comp["phys"]["rank"] == 1))
    return C

def print_all(Rs):
    OUT.clear()
    emit("=" * 100); emit("CONTINUAL AC-OPF: PHYSICS-AWARE CONSTRAINT-GUIDED REPLAY - SIMULATED RESULT TABLES ON PRE-SOLVED DATASETS"); emit("=" * 100)
    emit(f"generated : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}   python {sys.version.split()[0]} / torch {torch.__version__} / numpy {np.__version__} / scipy {scipy.__version__} / pandas {pd.__version__}")
    emit(f"N_DATA={N_DATA}  seeds={N_SEEDS}  max epochs={EPOCHS}  M={MEM_BUDGET}  device={DEVICE}")
    emit(f"systems processed (in order): {', '.join(R.system for R in Rs)}")
    emit("WARNING   : these numbers are SIMULATED by this script; they are NOT the numbers typed in the article.")
    emit("")
    # Per-system summary index at the top of the file
    emit("Per-system summary (rank of the proposed method, claim score):")
    for R in Rs:
        comp = composite(R)
        claims = check_claims(R, comp)
        emit(f"  {R.system:<8}  buses={R.N:>3}  gens={R.G:>3}  branches={R.E:>3}  "
             f"phys rank={comp['phys']['rank']}/{len(STRATS)}  "
             f"claims={sum(1 for _, ok in claims if ok)}/{len(claims)}")
    emit("")
    # Full per-system tables, in the same order as `Rs`
    for R in Rs: tables_for(R)
    os.makedirs(RES_DIR, exist_ok=True)
    with open(f"{RES_DIR}/tables.txt", "w", encoding="utf-8") as f: f.write("\n".join(OUT))
    print(f"\nSaved ALL tables for {len(Rs)} systems in ONE file: {os.path.abspath(RES_DIR + '/tables.txt')}  "
          f"(+ one CSV per table per system in {RES_DIR}/)")

# =====================================================================================
#  MAIN
# =====================================================================================
def main():
    global SYSTEMS, N_DATA, N_SEEDS, EPOCHS, PATIENCE, N_SOLVER_SAMPLES, MEM_SIZES
    ap = argparse.ArgumentParser(description="Settings live at the top of the file; flags only override them.")
    ap.add_argument("--mode", choices=["data", "all", "tables"], default="all"); ap.add_argument("--systems", nargs="+", default=None, choices=list(CASES))
    ap.add_argument("--all-systems", action="store_true"); ap.add_argument("--n-samples", type=int, default=None); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force-regen", action="store_true"); ap.add_argument("--seeds", type=int, default=None); ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-solver", action="store_true")
    a, _ = ap.parse_known_args()
    if a.all_systems: SYSTEMS = list(CASES)
    if a.systems: SYSTEMS = a.systems
    if a.seeds is not None: N_SEEDS = a.seeds
    if a.epochs is not None: EPOCHS = a.epochs
    if a.n_samples is not None: N_DATA = a.n_samples
    if a.quick: N_DATA, N_SEEDS, EPOCHS, PATIENCE, N_SOLVER_SAMPLES, MEM_SIZES = 2500, 1, 15, 5, 1, (100, 500)
    torch.manual_seed(SEED); np.random.seed(SEED)
    print(f"mode={a.mode} systems={SYSTEMS} device={DEVICE} N_DATA={N_DATA} seeds={N_SEEDS} epochs={EPOCHS}")
    os.makedirs(RES_DIR, exist_ok=True); Rs = []
    for s in SYSTEMS:
        pk = f"{RES_DIR}/out_{s}.pkl"
        if a.mode == "tables":
            if os.path.exists(pk):
                with open(pk, "rb") as f: Rs.append(pickle.load(f))
            else: print(f"  no cached results for {s}")
            continue
        # ---- per-system error isolation: any failure on this system skips to the next one ----
        print(f"\n=== DATA ({s}) ===")
        try:
            do_data(s, N_DATA, a.force_regen)
        except Exception as e:
            print(f"  [SKIP] {s}: none of {CASES[s]} could be loaded -- {type(e).__name__}: {e}")
            continue
        if a.mode == "data": continue
        try:
            D = load_system(s, N_DATA)
            print(f"=== CONTINUAL TRAIN / EVAL ({s}): {D.n} samples, {D.N} buses, {len(D.stages)} stages ===")
            t0 = time.time()
            R = run_system(D, N_SEEDS, RUN_SOLVER and not a.no_solver)
            print(f"  system time: {time.time()-t0:.0f}s")
            with open(pk, "wb") as f: pickle.dump(R, f)
            Rs.append(R)
        except Exception as e:
            print(f"  [SKIP] {s}: training/eval failed -- {type(e).__name__}: {e}")
            continue
    if Rs:
        print("\n" + "=" * 100 + "\nALL TABLES\n" + "=" * 100)
        print_all(Rs)
    else:
        print("\nNo systems completed; nothing to write.")

if __name__ == "__main__":
    main()
