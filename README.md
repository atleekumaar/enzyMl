# enzyMl: Mutation-Aware AI Enzyme Discovery & Engineering

A reproducible research codebase auditing and reproducing [EC-Bench](https://github.com/dsaeedeh/EC-Bench) (Davoudi et al., *Bioinformatics Advances*, 2026; MIT License), extended into an **AITHYRA-aligned, mutation-aware enzyme engineering framework** integrating **Squidly 3B**, **AlphaFold 3D pocket geometry**, **ESM-2 650M**, **ProteinMPNN**, and **EnzymeEngineeringDB (EnzEngDB V6)** for PET hydrolase bioremediation.

> **Live Interactive 3D Simulator & Research Explorer:** Enable GitHub Pages on `/docs` (`https://atleekumaar.github.io/enzyMl/`) or open [docs/index.html](docs/index.html) to interactively inspect *Is*PETase (`6EQE`), LCC (`4EB0`), and TfCut2 (`4CG1`) in 3D, click mutations to zoom onto active-site pockets, and test the live **Module E Catalytic-Gated Iterative Optimization Loop**.

---

## Key Verified Findings (Kaggle Tesla T4 GPU & CPU)

| Component / Experiment | Baseline / Method | Verified Result | Report |
|---|---|---|---|
| **EC-Bench 650M Scaling** | `ESM-2 650M` Centroid (80k HF stream) | `price-149` L4 wF1: `0.0274` (`35M`) &rarr; **`0.2461 [0.1756, 0.3146]`** | [REPRODUCIBILITY_REPORT.md](reports/REPRODUCIBILITY_REPORT.md) |
| **Enzyme Screening & Abstention** | Calibrated Gate (`T=0.45`) + Cosine-Margin | Gate **AUROC `0.9829`**, ECE `-63%`; `test_ec` L1 **`0.765 -> 0.947`** | [EXTENSIONS_REPORT.md](reports/EXTENSIONS_REPORT.md) |
| **Catalytic Triad Recovery** | `WRiegs/Squidly` (`esm2_t36_3B_UR50D`) | **9 / 9** exact catalytic triad matches vs. UniProt (`170.2s`) | [PART4_5_COMPLETION_REPORT.md](reports/PART4_5_COMPLETION_REPORT.md) |
| **PETase Cross-Family Holdout** | Leave-One-Family-Out (`ESM-2` + 3D) | **AUROC `0.96–1.00`** (`Brier 0.0878` with 3D structure) | [PART4_5_COMPLETION_REPORT.md](reports/PART4_5_COMPLETION_REPORT.md) |
| **New-to-Nature Evolution** | `EnzEngDB V6` (`n=36`, 15 scaffolds) | `ESM-2 650M PLL` **`Spearman ρ = -0.1759 [-0.4399, +0.1443]`** | [PART9_EVALUATION_REPORT.md](reports/PART9_EVALUATION_REPORT.md) |
| **Active-Site-Preserving Design** | `ProteinMPNN` (`53` pocket, `237` fixed) | **100%** triad-preserved designs; pocket NLL `1.4309` &rarr; **`0.6913`** | [PART6_8_COMPLETION_REPORT.md](reports/PART6_8_COMPLETION_REPORT.md) |
| **ESMFold Refolding Check** | `facebook/esmfold_v1` on Top 3 MPNN designs | **Triad CA-RMSD `0.095–0.113 Å`**, **Pocket pLDDT `0.97–0.98`** | [ESMFOLD_REFOLD_REPORT.md](reports/ESMFOLD_REFOLD_REPORT.md) |
| ***De Novo* Triad-Scaffolding** | `ProteinMPNN` (only 3 triad residues fixed) + `ESMFold` | `47.9–49.4%` seq ID vs WT, **100% triad preserved (`0.095–0.141 Å`)** | [AITHYRA_DENOVO_AND_VINA_REPORT.md](reports/AITHYRA_DENOVO_AND_VINA_REPORT.md) |
| **`AutoDock Vina` (`BHET/MHET`)** | Rigid apo `ESMFold` docking (`20×20×20 Å` box) | **`MPNN_Design_3`: `-1.164 / -0.536 kcal/mol`** (only non-clashing fit) | [AITHYRA_DENOVO_AND_VINA_REPORT.md](reports/AITHYRA_DENOVO_AND_VINA_REPORT.md) |
| **Substrate-Conditioned Kinetics** | `petadex/petai-labels-kinetics` (`n=434`, 208 enzymes) | GroupKFold `ESM-2 + SMILES` Ridge **`ρ = 0.3677 [0.275, 0.459]`**; **Cross-Modal MLP (`ESM-2 + Morgan`) `ρ = 0.5776 [0.4975, 0.6467]`** | [PART2_TRAINABLE_KINETICS_REPORT.md](reports/PART2_TRAINABLE_KINETICS_REPORT.md) |
| **Low-Homology Identity Splits** | Catalytic-Window (`GxSxG ±8aa`) + PhysChem MLP | Enzyme-Group **`ρ = 0.5772`**, 70% ID **`0.4043`**, 50% ID **`0.2530`**, **30% ID `0.3757 [0.288, 0.460]`** (vs `0.294` Ridge) | [PART3_CATALYTIC_SPLITS_REPORT.md](reports/PART3_CATALYTIC_SPLITS_REPORT.md) |
| **SOTA Kinetics (`SaProt` + 3D)** | `UniKP`-Tree, `DLKcat`-Attn, `SaProt-650M` | **Fused `3D-Contacts + SaProt-650M` MLP `ρ = 0.6211 [0.547, 0.684]`** (vs `0.598` `UniKP`, `0.594` `DLKcat`); `30% ID`: **`0.2734`** | [SOTA_AND_30ASSAY_REPORT.md](reports/SOTA_AND_30ASSAY_REPORT.md) |
| **30-Assay ProteinGym DMS** | `genbio-ai/ProteinGYM-DMS` (`n=3,600`, 30 assays) | `ESM-2 650M` Mean **`ρ = 0.2363`**, Mean **`Precision@10 = 0.4633`** | [SOTA_AND_30ASSAY_REPORT.md](reports/SOTA_AND_30ASSAY_REPORT.md) |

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
