# Future Viral Trophy Application Notes (Trophy B)

Date: 2026-12-11
Status: Deferred in favor of Trophy A (Macroevolution: `de-la-Pena2026-dz` 3 clades + `Maliet2018-bm` multi-clade Jetz birds), recorded cleanly for potential follow-up or companion viral application.
Literature basis: `matsengrp/nexus @ 849d5d6` (`Voznica2022-di`, `Xie2024-us`, `Zarebski2026-xw`, `Pinotti2025-ku`, `Thompson2024-gq`, `Thornton2026-va`, `Louca2021-ji`, `Kelly2023-iu`).

---

## Option B1: Multi-Cluster Viral Outbreak Phylodynamics Under Contact Tracing & Superspreading (`BDSS-CT` / `BDEI-CT`)

### Motivation & Literature Gap
- **Intractable simulator:** Partner-notification contact tracing in compartmental birth–death models (`BD-CT`, `BDEI-CT`, `BDSS-CT`; Zhukova & Gascuel 2024, https://doi.org/10.1101/2024.09.09.24313296) has **no closed-form phylogenetic likelihood** (contact notification creates non-local dependence between removal/sampling rates of linked lineages).
  - *Disambiguation verified from PDFs:* `Xie2024-us` (*MBE* 2024) does **not** use `BD-CT`; it uses standard `BDSS` with contact tracing solely to resolve polytomies in single Hong Kong SARS-CoV-2 wave trees. The actual `BD-CT`/`BDSS-CT` simulator already ships in `~/local/src/treesimulator` (`CTModel` in `treesimulator/mtbd_models.py`, parameters: notification prob $\upsilon$, removal speed-up $X_C$, sampling boost $X_p$, max notified contacts).
- **Exact multi-cluster pooling:** Every existing viral neural phylodynamics paper (`Voznica2022-di`, `Xie2024-us`, `Thompson2024-gq`, `Pinotti2025-ku`, `Zarebski2026-xw`) operates strictly on a **single tree** and cannot pool $K$ independent outbreak introduction clusters via $\sum_{k=1}^K \log p_\phi(\mathcal{T}_k \mid n_k, M, \theta)$.
- **Clock-free fallback & OOD adequacy:** `Pinotti2025-ku` (*Proc. R. Soc. B* 2026, p. 5) showed NPE failed silently on the 2014 Sierra Leone Ebola MCC tree due to OOD extrapolation and assumed a strict fixed molecular clock; `Thompson2024-gq` (p. 192) required manual $2\times$ branch-length rescaling on European SARS-CoV-2. `Shape-First` (`FARMRATS-SBI`) detects OOD trees directly via per-event NLL and provides a zero-retraining clock-free fallback ($P_{\phi_F}$).

### Candidate Empirical Datasets
1. **UK / Washington SARS-CoV-2 transmission lineages** (COG-UK / Nextstrain; dozens of independent introduction clusters, $n_k \in [30, 300]$).
2. **2014 Sierra Leone Ebola** (72-tip clade from `Pinotti2025-ku` / Gire et al. 2014 — direct test of NLE OOD detection on the MCC tree vs. BEAST posterior trees) + regional West African outbreak clusters.
3. **Zurich HIV-1 MSM cluster** ($n = 200$, `Voznica2022-di` / Rasmussen et al. 2017) + Swiss HIV Cohort multi-cluster subsets.
4. **2022–2024 mpox outbreak clusters** (weak early root-to-tip clock signal, ideal showcase for clock-free ranked-shape cross-checking).

---

## Option B2: Antigenic-Selection Inference in Seasonal Influenza A/H3N2 (`matsengrp/antigen-prime`)

### Motivation & Literature Gap
- **Intractable simulator:** `Thornton2026-va` (`github.com/matsengrp/antigen-prime`, Matsen/Bedford group) simulates coupled nucleotide HA sequence + 2D antigenic evolution across 3 geographical demes (30M hosts/deme, 40 yr) with host immune-memory selection.
- **Current gap verified from PDF:** `Thornton2026-va` has no phylogenetic likelihood and validates influenza's iconic ladder-like tree shape **purely by visual inspection** (p. 18; zero formal tree-shape or balance statistics).
- **FARMRATS-SBI opportunity:**
  - Train `Shape-First` on trees simulated across a grid/prior of antigenic mutation step size ($r_e$ mean), epitope nonsynonymous acceptance rate, and mutation rate $\mu$ (using `antigen-prime` directly or a fast lightweight antigenic-drift wrapper).
  - Apply to multi-season **Nextstrain seasonal influenza A/H3N2** clades (plus H1N1pdm and B/Victoria as lower-drift contrasts!), showing massive subdiagonal ($j \approx i - 1$) enrichment on neutral-deviation heatmaps, exact multi-season likelihood pooling, and nested shape-vs.-timing Fisher attribution.
