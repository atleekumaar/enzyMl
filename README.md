# EC-Bench Reproduction & Uncertainty-Aware Enzyme Discovery

A reproducible research codebase auditing and reproducing [EC-Bench](https://github.com/dsaeedeh/EC-Bench) (Davoudi et al., *Bioinformatics Advances*, 2026; MIT License), extended with **calibrated enzyme/non-enzyme gating**, **selective abstention**, **AlphaFold 3D structure fusion**, and **PET-hydrolase bioremediation screening**.

> **Interactive Research Explorer & 3D Protein Viewer:** Enable GitHub Pages on `/docs` (`https://atleekumaar.github.io/enzyMl/`) or open [docs/index.html](docs/index.html) to explore live charts, risk-coverage sliders, and interactive 3D PET-hydrolase structures (*Is*PETase `6EQE`, LCC `4EB0`, TfCut2 `4CG1`).

---

## Key Findings & What We Changed

| Dimension | Original EC-Bench | Our Contribution | Verified Result |
|---|---|---|---|
| **Pipeline & Reproducibility** | Bugs in `create_train_test_data.py` (`--threshod`, `clusterEns`, `sequence`) + 50 GB+ tarballs | Bug-fixed `src/ecbench/` + Hugging Face streaming (`DanielHesslow/SwissProt-EC`) | 25k stream in ~47s; 100% re-verified bundled tables |
| **Enzyme Screening (C2)** | Closed-world (all non-enzymes dropped) | Temperature-scaled gate (`T=0.45`) vs. reviewed non-catalytic UniProt controls | **AUROC `0.9829`**, **ECE `0.1325 -> 0.0487`** (-63%), **FDR `2.96%`** |
| **Abstention (C4)** | Forced `argmax` on low-confidence/OOD sequences | Cosine-margin Risk-Coverage abstention | `test_ec` L1 Acc: **`0.765 -> 0.947`**; `price-149`: **`0.711 -> 0.867`** |
| **3D Structure (C5)** | Filtered for AlphaFold PDBs, 0/10 models used 3D | 14-D CA contact/pLDDT vs. ESM-2 vs. Fusion (5-fold CV) | Structure-only `0.475` wF1; naive fusion `0.687` &le; Seq `0.698` &rarr; motivates local pocket graphs |
| **Bioremediation (Phase E)** | EC-only annotation | Curated PETase vs. non-PET-active controls | Both PETases &amp; controls carry `GxSxG` &rarr; motif/EC alone is insufficient |

---

## Visual Summary (300 DPI Paper Figures)

### 1. EC-Bench Homology Drop (100% vs. 30% Identity & Price-149)
![EC-Bench Homology Drop](reports/figures/fig1_ecbench_homology_drop.png)

### 2. Calibrated Enzyme Gate & Selective Abstention Risk-Coverage
![Calibration and Abstention](reports/figures/fig2_calibration_and_abstention.png)

### 3. Sequence vs. Global 3D Structure vs. Concatenated Fusion
![Sequence vs Structure Fusion](reports/figures/fig3_seq_struct_fusion.png)

---

## Repository Structure
- `docs/` — Phase A–F documentation + interactive GitHub Pages dashboard (`docs/index.html`)
- `src/` — Modular, unit-tested Python package (`ecbench`, `gating`, `uncertainty`, `structure_features`, `fusion`, `bioremediation`)
- `scripts/` — Verification & figure generation (`verify_bundled_baselines.py`, `generate_paper_figures.py`)
- `tests/` — Unit tests (`test_metrics.py`, `test_extensions.py`)
- `kaggle/` — Self-contained Kaggle GPU + Hugging Face streaming experiment kernels
- `reports/` — Verified baseline CSVs, Kaggle GPU registries, 300 DPI figures, and reports

## Attribution & License
- Upstream benchmark reference: `dsaeedeh/EC-Bench` (MIT License, Copyright 2025 Saeedeh Davoudi).
- All reproduced metrics and extensions are explicitly documented and separated from upstream reference code.
