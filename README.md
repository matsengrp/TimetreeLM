# farmrats2

Event-level parent-pointer autoregressive modeling of ranked tree shapes (`FARMRATS-Pointer`).

`farmrats2` implements the $O(n)$-event parent-pointer representation of isochronous and fully heterochronous ranked tree shapes, its exact discrete-hazard equivalence with lexicographic $\mathbf{F}$-matrix autoregressive models, exact neutral zero-initialization, diagnostic lower-triangular heatmaps, and an $O(n^2)$ causal pointer transformer with KV-cached sampling.

## Package Layout

Core modules operate directly in event space without constructing $\mathbf{F}$-matrices; $\mathbf{F}$-matrix conversions and bridges to the reference `farmrats` package are isolated in `farmrats2.shim`.

| Module | Responsibility |
| --- | --- |
| `farmrats2.events` | Validated `EventSequence` ($\mathcal{S}_n$), open-lineage dynamics $D_{i,j}$, enumeration, exact neutral law $q^{\mathrm{neut}}$, ballot-number diagonal law, and neutral sampling |
| `farmrats2.tree` | Pure-Python Newick parser and direct ranked tree $\leftrightarrow$ `EventSequence` conversion |
| `farmrats2.hazards` | Exact discrete hazard telescoping ($q \leftrightarrow p_{i,j}$) and neutral cell hazards |
| `farmrats2.tokenizer` | 7-feature causal event tokenizer ($\mathbf{u}_0, \dots, \mathbf{u}_{m-2}$) and variable-tip batching (`EventBatch`, `EventDataset`) |
| `farmrats2.model` | `FarmratsPointer` causal Transformer backbone, neutral-residual `PointerHead` ($W_Q = 0$ init), `DiagonalHead` (uniform or ballot init), and $O(n^2)$ KV-cached `sample()` |
| `farmrats2.training` | Maximum-likelihood training loop, NLL evaluation, and self-describing checkpoints |
| `farmrats2.diagnostics` | Lower-triangular heatmaps: direct $q_\phi/r_\phi$, neutral-deviation $\log(q_\phi/q^{\mathrm{neut}})$, and hazard-recovered cell $p_{\phi,i,j}$ and $\log P_\phi(F_{i,j}\mid F_{<(i,j)})$ |
| `farmrats2.shim` | Isolated $\Phi / \Psi$ ($\mathcal{F}_n \leftrightarrow \mathcal{S}_n$) bijection, non-trivial cell indexing, and exact conditional extraction from lexicographic `farmrats` cell-level models |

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

```python
import numpy as np
from farmrats2 import (
    FarmratsPointer,
    PointerConfig,
    TrainConfig,
    compute_diagnostic_grids,
    evaluate_nll,
    sample_neutral,
    train_pointer_model,
)

# 1. Sample or load ranked tree shapes directly as EventSequences
rng = np.random.default_rng(0)
seqs = [sample_neutral(n, isochronous=False, rng=rng) for n in rng.integers(4, 20, size=500)]

# 2. Construct FARMRATS-Pointer (initializes to exact neutral attachment + ballot diagonal)
model = FarmratsPointer(PointerConfig(isochronous=False, d_model=64, num_heads=4, num_layers=3))
print("Neutral init NLL:", evaluate_nll(model, seqs))

# 3. Train directly on variable-tip event sequences
result = train_pointer_model(model, seqs[:400], val_data=seqs[400:], config=TrainConfig(epochs=20))

# 4. O(n^2) KV-cached autoregressive sampling
sampled_seqs, log_probs = model.sample(n_tips=50, n_samples=16)

# 5. Lower-triangular diagnostic grids (direct q/r, neutral log-ratio, and recovered cell hazards)
grids = compute_diagnostic_grids(model, seqs[400:])
```

## Verification Summary

Run the unit and reference-equivalence test suite:

```bash
pytest -v
```

### 1. Exact Mathematical & Codebase Equivalence (`tests/`)
- **Bijection ($\Phi / \Psi$):** Verified against `farmrats.f_matrix.make_all_f_matrices` across all enumerated isochronous ($n \in [2, 7]$) and heterochronous ($n \in [2, 5]$) trees, plus random round-trips up to $n = 200$, with exact $D$- and $E$-matrix agreement.
- **Distributional equivalence:** Extracted exact event-level conditionals $(q, r)$ from lexicographic `farmrats` cell-level models (`constant_prob`, `ffn_separate`, `xf_shared_shared`, `xf_binary`, and their `*_vt` variable-tip counterparts) and verified exact per-tree log-likelihood and per-entry cell probability agreement.
- **Check 1 (Zero-initialization neutrality):** Verified `FarmratsPointer` at initialization against exact Yule/Kingman (isochronous) and neutral + ballot-number (heterochronous) probabilities to float64 machine precision ($\le 10^{-12}$) across $n \in \{2, 3, 4, 10, 50, 200, 500\}$.
- **Check 2 (Deterministic hazard identity):** Verified arbitrary random-weight models satisfy $\sum_{(i,j)\in\mathcal{N}(F)} \log P_\phi(F_{i,j}\mid F_{<(i,j)}) = \log P_\phi(\mathbf{s})$ to float64 machine precision across $n \in \{2, 3, 4, 10, 50, 200, 500\}$, and verified exact KV-cached sampling log-probabilities match parallel forward evaluation.

### 2. Empirical NLL Parity (`benchmarks/nll_parity.py`)

Held-out negative log-likelihood (nats / tree, lower is better) on heterochronous benchmarks (NVIDIA RTX 5050):

| Benchmark | Ground Truth | Cell-Level Lex (`xf_shared_shared_vt` / `xf_binary_vt`) | `FARMRATS-Pointer` (`d=64, L=3`) |
| --- | :---: | :---: | :---: |
| Beta-Bernoulli ($\alpha=1, \beta=1$, $n \in [3, 10]$) | 7.011 | 7.088 / 7.081 (42s / 40s) | 7.179 (22s) |
| Beta-Bernoulli ($\alpha=10, \beta=1$, $n \in [3, 10]$) | 2.120 | 2.141 / 2.136 (42s / 41s) | 2.157 (22s) |
| Grape-bunch (30 grapes, 5 shoulders, $n \le 40$) | 12.312 | 13.523 / 13.968 (PR #53 ref) | **12.388** (104s) |
| Wyatt / Jaffe B-cell ($n \in [3, 50]$, 5,542 test) | — | 9.011 / 9.109 (PR #53 ref) | **8.497** (129s) |
| Tang B-cell ($n \in [3, 50]$, 13,184 test) | — | 9.056 / 9.208 (PR #53 ref) | **8.806** (345s) |

### 3. Scaling Benchmark (`benchmarks/scaling_benchmark.py`)

Heterochronous `FARMRATS-Pointer` (`d_model=64`, 3 layers, 4 heads, batch size 8, NVIDIA RTX 5050):

| Leaves $n$ | Seq. len $L = 2n - 3$ | Forward (ms) | Train step (ms) | Peak GPU mem (MB) | KV-cached sample (ms/tree) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 17 | 0.64 | 2.15 | 34.8 | 4.21 |
| 50 | 97 | 0.62 | 2.20 | 45.0 | 24.82 |
| 200 | 397 | 1.64 | 15.09 | 94.2 | 102.57 |
| 500 | 997 | 7.47 | 87.17 | 323.7 | 258.27 |

For comparison at $n = 50$ (batch size 8), a smaller cell-level lexicographic transformer (`d_model=32`, 2 layers, $L = 4{,}752$) takes 177.5 ms/step and 265.0 MB VRAM (~81× slower and ~5.9× more memory).
