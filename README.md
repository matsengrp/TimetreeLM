# TimetreeLM (`timetreelm`)

Probabilistic language model for unlabeled isochronous and heterochronous phylogenetic ranked tree shapes and timetrees.

`timetreelm` implements the $O(n)$ event-sequence representation of isochronous and fully heterochronous ranked tree shapes, its exact discrete-hazard equivalence with lexicographic $\mathbf{F}$-matrix autoregressive models, exact neutral zero-initialization, shape-time waiting-time decoding, diagnostic lower-triangular heatmaps, and an $O(n^2)$ causal transformer with KV-cached sampling. Machine-checked Lean 4 proofs of the discrete combinatorial core, Proposition S2 (rank obstruction), and the deterministic analytical cores of Propositions S1, S4, and S5 live in [`lean/`](lean/README.md).

## Package Layout

The full joint model is **`TimetreeLM`** ($p_\phi(\mathbf{s}\mid\eta)\,p_\psi(\Delta\mathbf{t}\mid\mathbf{s},\eta,\tau)$), which pairs a ranked-shape component (`ConditionalShapeLM` / `EnsembleConditionalShapeLM`, or standalone unconditional `ShapeLM` for undated/clock-free trees) with a shape-conditioned waiting-time decoder (`ConditionalTimingDecoder` / `EnsembleTimingDecoder`). Core modules operate directly in event space without constructing $\mathbf{F}$-matrices; $\mathbf{F}$-matrix conversions and bridges to the reference cell-level `farmrats` package are isolated in `timetreelm.shim`.

| Module | Responsibility |
| --- | --- |
| `timetreelm.events` | Validated `EventSequence` ($\mathcal{S}_n$), open-lineage dynamics $D_{i,j}$, enumeration, exact neutral law $q^{\mathrm{neut}}$, ballot-number diagonal law, and neutral sampling |
| `timetreelm.tree` | Pure-Python Newick parser and direct ranked tree $\leftrightarrow$ `EventSequence` conversion |
| `timetreelm.hazards` | Exact discrete hazard telescoping ($q \leftrightarrow p_{i,j}$) and neutral cell hazards |
| `timetreelm.tokenizer` | 7-feature causal event tokenizer ($\mathbf{u}_0, \dots, \mathbf{u}_{m-2}$) and variable-tip batching (`EventBatch`, `EventDataset`) |
| `timetreelm.model` | Standalone unconditional ranked-shape component `ShapeLM` (`ShapeLMConfig`; aliases `FarmratsPointer`, `PointerConfig`), neutral-residual `PointerHead` ($W_Q = 0$ init), `DiagonalHead` (uniform or ballot init), and $O(n^2)$ KV-cached `sample()` |
| `timetreelm.training` | Maximum-likelihood training loop, NLL evaluation, and self-describing checkpoints for `ShapeLM` |
| `timetreelm.diagnostics` | Lower-triangular heatmaps: direct $q_\phi/r_\phi$, neutral-deviation $\log(q_\phi/q^{\mathrm{neut}})$, and hazard-recovered cell $p_{\phi,i,j}$ and $\log P_\phi(F_{i,j}\mid F_{<(i,j)})$ |
| `timetreelm.conditional` | Parameter-conditioned ranked-shape component `ConditionalShapeLM` (`ConditionalShapeLMConfig`, `EnsembleConditionalShapeLM`; aliases `ConditionalFarmratsPointer`, `ConditionalPointerConfig`, `EnsembleConditionalPointer`) for AdaLN/FiLM likelihood $p_\phi(\mathbf{s}\mid n, M, \eta)$ with KV-cached sampling |
| `timetreelm.timetree` | Unlabeled timetree representation (`Timetree`), inter-event intervals, and exact dimensional scaling |
| `timetreelm.timetree_model` | Full joint shape-time model **`TimetreeLM`** (alias `ShapeFirstTimetreeModel`), shape-conditioned waiting-time encoder--decoder (`ConditionalTimingDecoder`, `EnsembleTimingDecoder`), QMC evidence/posteriors, and nested shape-vs-timing Fisher decomposition |
| `timetreelm.simulators` | Parametric ranked tree-shape simulators & exact likelihoods: Ranked Aldous $\beta$-splitting, Discriminatory Coalescent $(d, p)$, and 4D parametric pointer model |
| `timetreelm.phylodynamics` | Viral phylodynamics simulators (BD, BDEI, BDSS) and exact Stadler unlabeled birth--death density |
| `timetreelm.macroevolution` | Macroevolutionary simulators (CRBD, DD, Protracted, ClaDS, ADS) and scale-free $\log\tau$ quadrature |
| `timetreelm.sbi` | Amortized conditional NLE training, multi-$K$ grid posteriors, autodiff surrogate MLE, and Bartlett score/Hessian calibration diagnostics |
| `timetreelm.shim` | Isolated $\Phi / \Psi$ ($\mathcal{F}_n \leftrightarrow \mathcal{S}_n$) bijection, non-trivial cell indexing, and exact conditional extraction from lexicographic `farmrats` cell-level models |

## Installation

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

To run the reference equivalence tests and benchmarks against a local checkout of `farmrats` (PR #53 lexicographic traversal branch):

```bash
uv pip install ete3 six PyQt5
uv pip install --no-deps -e ../farmrats
```

## Quickstart

### Full `TimetreeLM` (shape + timing)

```python
import numpy as np
import torch
from timetreelm import (
    ConditionalShapeLM,
    ConditionalShapeLMConfig,
    ConditionalTimingDecoder,
    TimetreeLM,
    TimingDecoderConfig,
    TrainConfig,
    simulate_bd,
    simulated_to_timetree,
    train_conditional_shape_lm,
    train_timing_decoder,
)

# 1. Simulate heterochronous birth-death timetrees with parameters theta = (R0, tau, rho)
rng = np.random.default_rng(0)
timetrees, thetas = [], []
for _ in range(200):
    r0 = float(rng.uniform(1.5, 4.0))
    tau = float(rng.uniform(2.0, 8.0))
    rho = float(rng.uniform(0.2, 0.8))
    sim = simulate_bd(
        r0=r0,
        infectious_period=tau,
        sampling_proba=rho,
        n_tips=int(rng.integers(15, 40)),
        rng=rng,
    )
    timetrees.append(simulated_to_timetree(sim))
    thetas.append([r0, tau, rho])
thetas_arr = np.asarray(thetas, dtype=np.float64)

# 2. Train the clock-free shape component p_phi(s | R0, rho) and waiting-time decoder p_psi(Delta t | s, R0, tau, rho)
shape_model = ConditionalShapeLM(
    ConditionalShapeLMConfig(theta_dim=2, isochronous=False, d_model=64, num_heads=4, num_layers=3)
)
timing_model = ConditionalTimingDecoder(
    TimingDecoderConfig(theta_dim=3, timescale_index=1, include_root_stem=True, d_model=64, num_heads=4)
)
train_conditional_shape_lm(
    shape_model,
    [tt.seq for tt in timetrees[:160]],
    thetas_arr[:160, [0, 2]],
    val_seqs=[tt.seq for tt in timetrees[160:]],
    val_thetas=thetas_arr[160:, [0, 2]],
    config=TrainConfig(epochs=20),
)
train_timing_decoder(
    timing_model,
    timetrees[:160],
    thetas_arr[:160],
    val_timetrees=timetrees[160:],
    val_thetas=thetas_arr[160:],
    config=TrainConfig(epochs=20),
)

# 3. Assemble TimetreeLM for joint scoring, clock-free/timing decomposition, and sampling
model = TimetreeLM(shape_model, timing_model, shape_param_indices=(0, 2))
theta_eval = torch.tensor(thetas_arr[160], dtype=torch.float32)
print("Joint log-density:", model.log_prob(timetrees[160], theta_eval).item())
print("Shape-only log-prob:", model.shape_log_prob(timetrees[160], theta_eval).item())
print("Timing log-density:", model.timing_log_prob(timetrees[160], theta_eval).item())

sampled_timetrees, sampled_lps = model.sample(n_tips=30, theta=theta_eval, n_samples=4)
```

### Standalone shape-only `ShapeLM` (undated / clock-free trees)

For undated phylogenies (such as BCR lineage trees) or unconditional shape density modeling, use `ShapeLM` directly:

```python
import numpy as np
from timetreelm import (
    ShapeLM,
    ShapeLMConfig,
    TrainConfig,
    compute_diagnostic_grids,
    evaluate_nll,
    sample_neutral,
    train_shape_lm,
)

rng = np.random.default_rng(0)
seqs = [sample_neutral(n, isochronous=False, rng=rng) for n in rng.integers(4, 20, size=500)]
shape_lm = ShapeLM(ShapeLMConfig(isochronous=False, d_model=64, num_heads=4, num_layers=3))
print("Neutral init NLL:", evaluate_nll(shape_lm, seqs))
train_shape_lm(shape_lm, seqs[:400], val_data=seqs[400:], config=TrainConfig(epochs=20))
sampled_seqs, log_probs = shape_lm.sample(n_tips=50, n_samples=16)
grids = compute_diagnostic_grids(shape_lm, seqs[400:])
```

## Verification Summary

Run the unit and reference-equivalence test suite:

```bash
pytest -v
```

### 1. Exact Mathematical & Codebase Equivalence (`tests/`)
- **Bijection ($\Phi / \Psi$):** Verified against `farmrats.f_matrix.make_all_f_matrices` across all enumerated isochronous ($n \in [2, 7]$) and heterochronous ($n \in [2, 5]$) trees, plus random round-trips up to $n = 200$, with exact $D$- and $E$-matrix agreement.
- **Distributional equivalence:** Extracted exact event-level conditionals $(q, r)$ from lexicographic `farmrats` cell-level models (`constant_prob`, `ffn_separate`, `xf_shared_shared`, `xf_binary`, and their `*_vt` variable-tip counterparts) and verified exact per-tree log-likelihood and per-entry cell probability agreement.
- **Check 1 (Zero-initialization neutrality):** Verified `ShapeLM` at initialization against exact Yule/Kingman (isochronous) and neutral + ballot-number (heterochronous) probabilities to float64 machine precision ($\le 10^{-12}$) across $n \in \{2, 3, 4, 10, 50, 200, 500\}$.
- **Check 2 (Deterministic hazard identity):** Verified arbitrary random-weight models satisfy $\sum_{(i,j)\in\mathcal{N}(F)} \log P_\phi(F_{i,j}\mid F_{<(i,j)}) = \log P_\phi(\mathbf{s})$ to float64 machine precision across $n \in \{2, 3, 4, 10, 50, 200, 500\}$, and verified exact KV-cached sampling log-probabilities match parallel forward evaluation.

### 2. Empirical NLL Parity (`benchmarks/nll_parity.py`)

Held-out negative log-likelihood (nats / tree, lower is better) on heterochronous benchmarks. Every model rerun here trains with no validation set and is scored at its final epoch (rerun 2026-12-14 at `846db07` on an RTX PRO 6000; JSONs in `matsengrp/TimetreeLM-experiments` `results/nll_parity/`). Cells marked PR #53 are the earlier published `farmrats` reference runs.

| Benchmark | Ground Truth | Cell-Level Lex (`xf_shared_shared_vt` / `xf_binary_vt`) | `TimetreeLM` `ShapeLM` (`d=64, L=3`) |
| --- | :---: | :---: | :---: |
| Beta-Bernoulli ($\alpha=1, \beta=1$, $n \in [3, 10]$) | 7.011 | 7.092 / 7.109 (18s / 14s) | 7.198 (23s) |
| Beta-Bernoulli ($\alpha=10, \beta=1$, $n \in [3, 10]$) | 2.120 | 2.135 / 2.140 (16s / 14s) | 2.168 (22s) |
| Grape-bunch (30 grapes, 5 shoulders, $n \le 40$) | 12.312 | 13.523 / 13.968 (PR #53 ref) | **12.419** (87s) |
| Wyatt / Jaffe B-cell ($n \in [3, 50]$, 5,542 test) | — | 9.038 / 9.137 (PR #53 lex, 5,525-tree test split) | **8.584** (117s) |
| Tang B-cell ($n \in [3, 50]$, 13,184 test) | — | 9.056 / 9.208 (PR #53 ref) | **8.846** (196s) |

### 3. Scaling Benchmark (`benchmarks/scaling_benchmark.py`)

Heterochronous `ShapeLM` (`d_model=64`, 3 layers, 4 heads, batch size 8, NVIDIA RTX 5050):

| Leaves $n$ | Seq. len $L = 2n - 3$ | Forward (ms) | Train step (ms) | Peak GPU mem (MB) | KV-cached sample (ms/tree) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 17 | 0.64 | 2.15 | 34.8 | 4.21 |
| 50 | 97 | 0.62 | 2.20 | 45.0 | 24.82 |
| 200 | 397 | 1.64 | 15.09 | 94.2 | 102.57 |
| 500 | 997 | 7.47 | 87.17 | 323.7 | 258.27 |

For comparison at $n = 50$ (batch size 8), a smaller cell-level lexicographic transformer (`d_model=32`, 2 layers, $L = 4{,}752$) takes 177.5 ms/step and 265.0 MB VRAM (~81× slower and ~5.9× more memory).

### 4. Simulation-Based Inference Stage-0 Parameter Recovery (`benchmarks/sbi_recovery.py`)

`ConditionalShapeLM` (AdaLN/FiLM, `d_model=64`, 3 layers) trained on simulated `(tree, theta)` pairs recovers parameters accurately via exact multi-$K$ log-likelihood aggregation and passes Bartlett score/Hessian calibration:

| Parametric family | Exact vs. Surrogate Val NLL (gap) | $K=50$ Recovery ($r$ / $R^2$ / RMSE) | 90% CI coverage ($K=50$) | Bartlett score $z$-score |
| --- | :---: | :---: | :---: | :---: |
| Ranked Aldous $\beta$-splitting (iso, $\beta \in [-1.5, 4]$) | 51.330 vs. 51.353 (`+0.023`) | $\beta$: `0.964` / `0.928` / `0.401` (exact: `0.378`) | 85.0% ($K=1$: 95.0%, $K=10$: 92.5%) | `-0.96` |
| Discriminatory Coalescent (het, $d \in [0, 0.9], p \in [0, 5]$) | 53.761 vs. 53.944 (`+0.184`) | $d$: `0.984` / `0.961` / `0.040`; $p$: `0.983` / `0.967` / `0.246` | $d$: 93.3%, $p$: 86.7% | `[-0.10, +0.04]` |
| 4D Parametric Pointer (het, $\theta \in [-1.5, 1.5]^4$) | 36.994 vs. 37.019 (`+0.025`) | $\theta_0$: `0.985`/`0.968`, $\theta_2$: `0.994`/`0.985`, $\theta_3$: `0.926`/`0.827`, $\theta_1$: `0.791` | — (autodiff MLE) | `[-0.51, -0.04, +0.44, -0.57]` |

### 5. Viral Phylodynamics Benchmark vs. PhyloDeep & BEAST2 (`benchmarks/phylodeep_track_a.py`, `benchmarks/phylodeep_track_b.py`)

Benchmarked on PhyloDeep's published `LARGE` `Fig_3` 300-tree test set ($n \in [200, 500]$, 100 trees/model across BD, BDEI, BDSS), training `TimetreeLM` (`Shape-First` timetree NLE) on **6,000 trees/model** (667× fewer than PhyloDeep's 4M trees/model):

- **Analytical BD density parity (`Fig_3` 100 BD trees):** Exact Stadler unlabeled BD NLL `1109.32` vs. `Shape-First` NLE `1110.98` (**$r = 0.99999$**, mean gap **`0.0029` nats/event**, exact $+\log(n!)$ labeled-vs-unlabeled offset `4.55e-13`).
- **3-way model selection (`Fig_3` 300 trees):** `Shape-First` Timetree **`93.3%`** (`BD 87%`, `BDEI 97%`, `BDSS 96%`), Ranked-Shape-Only **`91.7%`**, vs. published PhyloDeep `CNN-CBLV` (**`91.7%`**) and `FFNN-SS` (**`91.7%`**).
- **Monotone clock-warp stress test (150 `Fig_3` trees):** Ranked-shape `TimetreeLM` is bit-for-bit invariant (**`90.7%`**, `diff = 0.0`, $R_0$ MRE `0.096`) under power ($\alpha \in \{0.5, 2.0\}$) and piecewise $4\times$ warps, while `CNN-CBLV` drops to `72.0%–74.0%` and `FFNN-SS` drops to `68.7%–71.3%`.
- **Nested Shape-vs.-Timing Fisher decomposition:** `88.8%` of BDSS $X_{\mathrm{SS}}$ and `83.8%` of BDSS $f_{\mathrm{SS}}$ Fisher information lives in ranked tree shape alone (`0.0%` for absolute timescale $1/\gamma$); `KL(BD || Neutral)` puts `0.0%` (`0.02` / `138.26` nats) off-diagonal.

### 6. Macroevolutionary Trophy Application (`benchmarks/macroevolution_trophy_a.py`)

Isochronous `Shape-First` NLE across `CRBD`, `DD`, `Protracted`, and `ClaDS` ($n \in [50, 700]$, 6,000 train trees/model):

- **Gate G1 zero-shape control:** Trained `CRBD` shape control gives `KL(CRBD_shape || Yule) = 0.0001` nats/tree.
- **4-way model selection (400 held-out trees):** **`85.5%`** (`CRBD 78%`, `DD 75%`, `Protracted 99%`, `ClaDS 90%`); `ClaDS` nested Fisher decomposition shows **`89.4%`** of $\sigma$ and **`64.6%`** of $\alpha_{\mathrm{clads}}$ information resides in ranked shape alone (`100.0%` of $\tau = 1/\lambda_0$ in waiting times).
- **Resolving `de-la-Pena2026-dz`'s empirical clades:** All three empirical phylogenies overwhelmingly favor `ClaDS` under both full timetree and clock-free ranked shape (`cetaceans` $n=87$: $\log\mathrm{BF} = +13.0$ / $+15.1$; `conifers` $n=489$: $+60.2$ / $+52.3$; `eucalypts` $n=674$: $+676.3$ / $+546.6$), and posterior-predictive `ClaDS` resolves the Colless tree-balance inadequacy on `cetaceans` and `eucalypts` where homogeneous models fail.
- **All 42 empirical Jetz bird clades ($n \in [54, 316]$, `Maliet2018-bm` / Maliet et al. 2019):** Per-clade `Shape-First` posteriors correlate strongly with published ClaDS2 MCMC MAPs ($\sigma$: $r = 0.812$, $\alpha$: $r = 0.868$, $\log \lambda_0$: $r = 0.886$); exact 42-clade pooling favors `ClaDS` by $+252.1$ log-BF over `DD` and $+440.0$ over `CRBD` (`+330.8` from ranked shape alone).
