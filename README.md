# Continual Learning for AC Optimal Power Flow

A reproducible Python research codebase for studying sequential learning under changing operating conditions in AC optimal power flow (AC-OPF). The implementation combines supervised neural-network training, bounded replay memory, physics-informed sample selection, and an optional inference-time power-balance projection.

> **Scope of this repository:** This README documents the software workflow and how to run it. It does not disclose or reproduce any unpublished manuscript, manuscript-specific claims, or paper results. Outputs produced by the program should be treated as experimental results from the actual run and independently validated before being reported.

---

## Contents

- [Overview](#overview)
- [What the implementation does](#what-the-implementation-does)
- [Sequential operating-condition stages](#sequential-operating-condition-stages)
- [Learning and replay strategies](#learning-and-replay-strategies)
- [Physics-aware sample selection](#physics-aware-sample-selection)
- [Inference-time projection](#inference-time-projection)
- [Benchmark data](#benchmark-data)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running experiments](#running-experiments)
- [Outputs](#outputs)
- [Evaluation measures](#evaluation-measures)
- [Reproducibility](#reproducibility)
- [Implementation notes and limitations](#implementation-notes-and-limitations)
- [Troubleshooting](#troubleshooting)
- [Suggested repository structure](#suggested-repository-structure)
- [Citation and license](#citation-and-license)

## Overview

AC-OPF maps network operating conditions—principally active and reactive power demand—to an operating point containing generator active/reactive outputs and bus voltage magnitudes/angles. A learned surrogate can reduce repeated optimization effort, but its performance may deteriorate when the operating-condition distribution changes over time.

This code provides an experimental framework for evaluating that problem in a sequential setting. It:

1. Loads pre-solved AC-OPF scenarios from supported benchmark datasets.
2. Organizes scenarios into five operating-condition stages.
3. Trains a multilayer perceptron (MLP) to predict OPF solution variables from nodal demand.
4. Compares six continual-learning/replay strategies.
5. Scores candidate replay samples using prediction error, constraint-related indicators, and diversity.
6. Optionally applies a bounded, backtracking projection to predicted voltage variables at inference.
7. Evaluates prediction accuracy, feasibility, cost consistency, forgetting, memory use, and computational time.
8. Saves per-system result objects and consolidated tables/CSV files.

The code is intended for research experimentation and methodological inspection. It is not a production-grade grid-control system, an AC-OPF solver replacement, or a guarantee that a neural prediction is globally optimal or feasible.

## What the implementation does

### Input and output mapping

For each scenario, the input vector is formed by concatenating nodal active and reactive demand:

\[
\mathbf{x} = [\mathbf{P}_d,\mathbf{Q}_d].
\]

The supervised target concatenates generator active/reactive power and bus voltage magnitude/angle:

\[
\mathbf{y} = [\mathbf{P}_g,\mathbf{Q}_g,\mathbf{V}_m,\boldsymbol{\theta}].
\]

The network uses a fully connected MLP with hidden widths configured in the source file. Input and output variables are normalized using statistics calculated from the first-stage training partition. Small scale floors are applied to avoid unstable normalization for variables with very low variance.

### Neural model

The current implementation uses a PyTorch MLP with ReLU hidden activations and a linear output layer. Training uses Adam, mini-batches, mean-squared error, and validation-based early stopping.

The code does not currently implement a graph neural network, transformer, or neural operator. The network topology is used by the physical calculations and constraint evaluation; the predictor itself is an MLP.

## Sequential operating-condition stages

The data loader creates five stages from the available pre-solved scenarios. Stage assignment is based on total active demand and the spatial distribution of demand across buses.

| Stage | Operating-condition group | Selection principle |
|---|---|---|
| 1 | Nominal loading | Middle loading range, lower spatial deviation |
| 2 | Increased loading | Approximately the 60th–80th percentile of total load |
| 3 | Redistributed demand | Middle loading range, higher spatial deviation |
| 4 | Stressed loading | Highest 20% of total load |
| 5 | Renewable-heavy proxy | Lowest 20% of net load, used as a proxy rather than explicit renewable modeling |

The groups are balanced to the size of the smallest group before the sequential experiment. Each stage is then split into training, validation, and test partitions using the configured proportions (70%, 15%, and 15% by default).

**Interpretation note:** Stage 5 is a low-net-load proxy constructed from the available demand data. It should not be interpreted as a full renewable-generation model unless renewable injections are explicitly represented in the input data.

## Learning and replay strategies

The implementation compares six strategies:

| Identifier | Strategy | Description |
|---|---|---|
| `static` | Static initial model | Train on Stage 1 and do not update the model afterward |
| `ft` | Naive fine-tuning | Continue training on the current stage only |
| `full` | Full retraining | Retrain using the accumulated training data from all stages seen so far |
| `rand` | Random replay | Train on current-stage data plus a bounded randomly selected replay buffer |
| `sel` | Physics-aware selection only | Use physics-aware replay selection without the proposed inference projection; an ablation |
| `phys` | Physics-aware replay | Use the same replay-selection/training path as `sel`, with inference-time voltage projection enabled |

The replay methods retain a bounded set of past samples. The `full` strategy instead uses accumulated historical training data and therefore has a growing data requirement.

### Important implementation detail: `sel` and `phys`

In the current source, when both `sel` and `phys` are run together, they intentionally share the same trained model and selected replay buffer. Their distinction is the inference-time projection used for `phys`. This makes the comparison an inference-stage ablation, not two independently trained continual-learning algorithms. Keep this implementation detail in mind when interpreting the ablation.

## Physics-aware sample selection

The replay selector combines three ranked criteria:

- **Prediction error:** discrepancy between the current model output and the reference target.
- **Constraint-related score:** indicators associated with voltage, generator, branch-flow, and power-balance constraints.
- **Diversity:** distance from previously retained samples in the normalized input space.

The criteria are rank-normalized and combined using configurable weights. A stochastic top-\(k\) selection mechanism is then used to select the replay buffer.

This selection mechanism is designed to retain samples that are informative from more than one perspective: model error, proximity to operating limits or physical inconsistency, and coverage of the input space.

## Inference-time projection

For the `phys` strategy, the source includes a projection step that updates predicted bus voltage magnitudes and angles while holding predicted generator active/reactive outputs fixed.

The projection:

- evaluates the AC power-balance residual;
- computes a gradient-based update direction for voltage magnitude and angle;
- clamps voltage magnitudes to the bus-specific lower and upper bounds;
- clamps voltage angles to the configured angular interval;
- uses a per-sample backtracking line search; and
- accepts a candidate update only when it reduces that sample's squared power-balance residual.

The line search is intended to prevent an accepted projection step from increasing the evaluated power-balance residual relative to the preceding iterate. It does **not** establish full AC-OPF feasibility: generator limits, branch thermal limits, global optimality, and all other constraints must still be checked independently.

## Benchmark data

The source configures five system identifiers:

- `case14`
- `case30`
- `case57`
- `case118`
- `case300`

Data are loaded through `torch_geometric.datasets.OPFDataset` and cached locally after the first successful load.

### Case-name fallback

The `case300` identifier tries the requested 300-bus case first and then attempts `pglib_opf_case500_goc` as a fallback. The installed PyG dataset collection may not provide the requested 300-bus case. If the fallback is used, the resulting network is a 500-bus case and must be identified as such in any report. Do not label those results as IEEE 300-bus results.

The program records the case name actually loaded in the cached dataset. Always inspect the run log and saved metadata to confirm which network was used.

### Data provenance

The experiment relies on pre-solved OPF scenarios supplied by the dataset. The code uses their operating-point labels as supervised targets; it does not generate a new independent ground-truth OPF solution for every sample during ordinary neural-network training.

A separate SLSQP-based reference solve is optionally run on a small number of samples for timing/reference purposes. It is not the source of all training labels.

## Installation

Python 3.10 or 3.11 is a reasonable starting point. Install PyTorch and PyTorch Geometric versions compatible with your Python version and hardware.

### 1. Create an environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

### 2. Install core dependencies

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy
```

Install the appropriate PyTorch build for your CPU or CUDA environment by following the official PyTorch installation selector.

Then install PyTorch Geometric according to its official installation instructions and the installed PyTorch version.

Core libraries used by the script include:

- Python standard library
- NumPy
- pandas
- SciPy
- PyTorch
- PyTorch Geometric

The optional reference optimization uses `scipy.optimize.minimize` and PyTorch automatic differentiation utilities.

## Configuration

Most experiment settings are grouped near the top of the Python source file under the configuration section. Edit those constants before launching a run.

| Setting | Purpose | Default in supplied source |
|---|---|---:|
| `N_DATA` | Maximum number of scenarios loaded per system | `1500` |
| `EPOCHS` | Maximum training epochs | `200` |
| `N_SEEDS` | Number of random seeds | `3` |
| `MEM_BUDGET` | Main replay-memory budget | `500` |
| `MEM_SIZES` | Replay-memory sizes for sensitivity analysis | `(100, 500, 2000)` |
| `PROJ_STEPS` | Maximum voltage-projection iterations | `6` |
| `PROJ_LR` | Initial projection step size | `0.05` |
| `PROJ_BACKTRACK` | Number of backtracking trials | `10` |
| `SOLVER_MAX_BUSES` | Bus-count threshold for skipping dense reference solves | `200` |
| `SPLIT` | Train/validation/test proportions | `(0.70, 0.15, 0.15)` |
| `HIDDEN` | MLP hidden-layer widths | `(256, 256, 128)` |
| `BATCH_SIZE` | Training mini-batch size | `256` |
| `LR` | Adam learning rate | `1e-3` |
| `PATIENCE` | Early-stopping patience | `30` |
| `SEED` | Base random seed | `42` |

The source also defines constraint tolerances, replay-selection weights, directory names, and solver settings. Review those values before comparing experiments.

**Tip:** Keep a copy of the exact source and configuration used for each experiment. Changing a setting should be accompanied by a new run identifier and a preserved configuration record.

## Running experiments

Assume the main Python file is saved as `continual_acopf.py`. Replace this filename with the actual name used in your repository.

### Run the configured experiment

```bash
python continual_acopf.py
```

The default mode is `all`: load/cache data, run the continual-learning experiments, and write result tables.

### Run selected systems

```bash
python continual_acopf.py --systems case14 case30 case57
```

### Run all configured systems

```bash
python continual_acopf.py --all-systems
```

### Prepare/cache data only

```bash
python continual_acopf.py --mode data
```

### Rebuild tables from saved result objects

```bash
python continual_acopf.py --mode tables
```

This mode reads previously saved per-system result objects. It does not retrain models.

### Override sample count, seeds, or epochs

```bash
python continual_acopf.py --systems case14 case30 --n-samples 1000 --seeds 2 --epochs 50
```

### Force dataset regeneration

```bash
python continual_acopf.py --force-regen
```

Use this only when you intentionally want to rebuild the cached dataset.

### Skip the optional reference solver

```bash
python continual_acopf.py --no-solver
```

This can reduce runtime, especially when reference solves are expensive.

### Quick mode

```bash
python continual_acopf.py --quick
```

Quick mode changes several settings together for a preliminary run. It is useful for checking the environment and code path, but it is not a substitute for the full configured experiment. Check the console output to see the effective settings.

## Outputs

The source uses two main working directories:

```text
data_cl/
results_cl/
```

### Dataset cache

Cached datasets are written with names of the form:

```text
data_cl/<system>_N<sample_count>.pt
```

### Per-system result objects

Each completed system is saved as a pickle result object:

```text
results_cl/out_<system>.pkl
```

These objects are used by the `--mode tables` workflow. Pickle files should only be loaded from trusted sources.

### Consolidated tables

The program writes a consolidated text report:

```text
results_cl/tables.txt
```

It also writes CSV files for individual tables and systems in `results_cl/`. The generated report includes, where available:

- stage composition and sample counts;
- prediction accuracy;
- stage-wise performance evolution;
- forgetting matrices and summary measures;
- feasibility and constraint violations;
- objective-cost consistency;
- inference and update timing;
- retained replay-memory sizes;
- replay-memory-size sensitivity;
- composite comparisons; and
- automatic checks of configured qualitative conditions.

The exact set of completed systems depends on successful dataset loading and execution. The script isolates some system-level failures and continues to subsequent systems; therefore, verify the run log and output files rather than assuming every requested case completed.

## Evaluation measures

The report includes several families of metrics.

### Prediction accuracy

Root-mean-square errors are calculated for:

- generator active power, \(P_g\);
- generator reactive power, \(Q_g\);
- bus voltage magnitude, \(V_m\); and
- bus voltage angle, \(\theta\).

The units and scaling depend on the source dataset and the implementation's normalization conventions. Check the code and dataset metadata before comparing values across external studies.

### Physical feasibility

The evaluator calculates:

- power-balance residual magnitude;
- bus-voltage bound violations;
- generator active/reactive bound violations;
- branch apparent-power limit violations; and
- feasibility rates under configured standard and strict tolerances.

A feasibility rate is meaningful only together with its exact tolerances and the set of constraints included in the calculation.

### Objective-cost consistency

The code evaluates a quadratic generator-cost expression using predicted active generation and compares it with the cost computed from the reference generation. This is a cost-consistency diagnostic; it is not, by itself, proof of global optimality.

### Continual-learning behavior

The script tracks stage-wise performance, forgetting, backward transfer, adaptation, and retained-memory size. Interpret these metrics with the exact stage/test-set convention used by the implementation.

### Computational measures

The report includes inference timing, update/training timing, and optional comparison with the reference solver. Timing depends on hardware, device selection, warm-up, batch size, and solver configuration. Report the hardware/software environment when publishing timings.

## Reproducibility

The implementation sets base random seeds for NumPy and PyTorch and derives stable seeds for several stage- and strategy-specific operations. However, exact bitwise reproducibility is not guaranteed across:

- different PyTorch/CUDA versions;
- different GPU architectures;
- CPU versus GPU execution;
- nondeterministic backend kernels;
- different PyG dataset versions; or
- changed source data and configuration.

For a reproducible experiment archive, preserve:

1. the exact source revision;
2. the complete console log;
3. all configuration values;
4. Python, PyTorch, PyG, NumPy, pandas, and SciPy versions;
5. CPU/GPU model and CUDA details;
6. the exact benchmark case name actually loaded;
7. dataset cache provenance; and
8. all result objects and generated CSV/text tables.

## Implementation notes and limitations

Please read these points before using the code for scientific conclusions.

1. **Supervised labels:** the neural model learns from pre-solved dataset scenarios. Dataset provenance and the quality of those labels directly affect the results.
2. **Case fallback:** the `case300` key can fall back to a 500-bus case if the requested case is unavailable. Verify the actual case name.
3. **Renewable-heavy stage:** the fifth stage is constructed using low net load as a proxy. It is not a detailed renewable dispatch model.
4. **Projection scope:** inference projection adjusts voltage magnitude and angle while holding generator predictions fixed. It reduces the evaluated power-balance residual when a step is accepted, but does not guarantee all constraints or optimality.
5. **Reference solver scope:** the optional SLSQP routine is limited to a small number of samples and is skipped above a configured network-size threshold. It should not be interpreted as a comprehensive solver benchmark.
6. **Ablation coupling:** when both `sel` and `phys` are enabled, they share the model and replay buffer; their difference is the inference-time projection.
7. **Composite score:** the composite score is a normalized aggregation over the strategies and metrics configured in the source. Its ranking depends on the selected metrics, normalization, and candidate methods.
8. **Execution failures:** a system may be skipped if dataset loading or training/evaluation fails. Confirm that output files exist for every system included in a claimed comparison.
9. **Research validation:** independently inspect data splits, constraint definitions, solver settings, and statistical variability before using results in a publication or operational decision.

## Troubleshooting

### `ModuleNotFoundError: torch_geometric`

Install PyTorch Geometric using instructions compatible with your installed PyTorch build.

### Dataset download or case loading fails

Check internet access, PyG dataset availability, and the case name. The code tries the configured candidate names in order. Read the console log to identify the case actually loaded.

### CUDA out-of-memory

Try a smaller `N_DATA`, smaller batch size, fewer replay samples, or CPU execution. Record any changed configuration because results and timing will not be directly comparable with the default setup.

### A system is missing from `tables.txt`

Inspect the console output for `[SKIP]` messages. A failed dataset load or training/evaluation run may cause the system to be omitted.

### `--mode tables` produces no tables

This mode requires existing `results_cl/out_<system>.pkl` files. Run the experiment first, or select systems for which cached result objects are available.

### Long runtime

The optional reference solver can be expensive. Try `--no-solver` for an initial run. You can also test the workflow with a smaller sample count and fewer epochs before launching the full experiment.

## Suggested repository structure

A clean public repository could use the following layout:

```text
repository/
├── README.md
├── continual_acopf.py
├── requirements.txt
├── .gitignore
├── data_cl/                 # generated cache; normally not committed
├── data_pyg/                # downloaded benchmark data; normally not committed
└── results_cl/              # generated results; commit selectively if appropriate
```

Example `.gitignore`:

```gitignore
.venv/
__pycache__/
*.py[cod]
data_cl/
data_pyg/
results_cl/*.pkl
```

If you decide to publish selected result tables, include the configuration and environment metadata needed to interpret them. Avoid committing large downloaded datasets or transient cache files unless the repository has a clear data-distribution policy.

## Citation and license

If you use this software in academic work, cite the repository's public release using its archived DOI or the citation metadata supplied by the maintainers, once available.

No license is specified here. Before publishing or accepting external contributions, add an explicit license file and verify that the benchmark datasets and dependencies are used in accordance with their respective terms.

---

## Disclaimer

This repository is provided for research and educational use. It is not intended for direct control of power-system equipment. Users are responsible for validating model predictions, physical constraints, benchmark provenance, and computational results before drawing conclusions or deploying any component.
