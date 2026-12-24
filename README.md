# enzyMl — Mutation-Aware AI Enzyme Discovery, Kinetics & 3D Engineering Platform

[![Live 3D Simulator](https://img.shields.io/badge/Live_Simulator-GitHub_Pages-10b981?style=flat-square)](https://atleekumaar.github.io/enzyMl/)
[![Tests](https://img.shields.io/badge/Unit_Tests-19_Passed_(CPU)-38bdf8?style=flat-square)](tests/)
[![Compute](https://img.shields.io/badge/Heavy_Compute-Kaggle_T4_GPU_%2B_HF_Streaming-a78bfa?style=flat-square)](kaggle/)

**enzyMl** is a reproducible computational protein engineering framework that extends [EC-Bench](https://github.com/dsaeedeh/EC-Bench) (Davoudi et al., *Bioinformatics Advances*, 2026; MIT License) into an end-to-end **enzyme discovery, catalytic-site verification, substrate-conditioned kinetics, and active-site-preserving protein design** system, demonstrated on **PET hydrolase bioremediation**.

> **Live 12-Module Interactive 3D Simulator:** **[https://atleekumaar.github.io/enzyMl/](https://atleekumaar.github.io/enzyMl/)**  
> Inspect *Is*PETase (`6EQE`), LCC (`4EB0`), TfCut2 (`4CG1`), and PET-analog co-crystal (`5XH3`) in spinning 3D, run in-place `▶ Auto-Docking`, compare Native vs. `ProteinMPNN + ESMFold` folds side-by-side, filter `434` out-of-fold kinetics predictions, simulate `Triad-Gated` Pareto evolution, triage variants, and export ranked CSVs (with instant in-memory PDB caching and Dark/Light theme support).

[![enzyMl 3D Spinning Simulator Preview](reports/figures/simulator_3d_preview.gif)](https://atleekumaar.github.io/enzyMl/)

---

## Impact & What We Built

1. **Exposed Homology & Evolution Failure Modes:** Quantified how EC predictors collapse under `30%` sequence-identity and `price-149` splits, and proved that zero-shot `ESM-2 650M` likelihood works on natural *Is*PETase variants (`ρ = 0.8076`) but fails on non-natural directed-evolution substrates in `EnzEngDB V6` (`ρ = -0.1759`).
2. **Calibrated Screening & Abstention:** Built a temperature-scaled Enzyme Gate (`AUROC 0.9829`, ECE `-63%`) with selective risk–coverage abstention (`test_ec` L1 accuracy `0.7650 → 0.9468`).
3. **Structure- & Substrate-Conditioned Kinetics (`ρ = 0.6211`):** Combined `186/186` `ESM-2` 3D contact maps + off-the-shelf `SaProt-650M` + `RDKit` Morgan/PhysChem features to beat `Ridge` (`0.4582`), `DLKcat`-style Cross-Attention (`0.5935`), and `UniKP`-style Tree Ensemble (`0.5976`) on `petadex` kinetics, and benchmarked true low-homology generalization (`30% / 50% / 70%` identity cluster holdouts).
4. **Active-Site-Preserving & *De Novo* Design + Docking Validation:** Verified `100%` catalytic triad preservation across `ProteinMPNN` pocket redesigns (`0.095–0.113 Å` triad CA-RMSD), *de novo* triad-only scaffolding (`47.9–49.4%` identity, `0.0946–0.1407 Å` triad CA-RMSD), and `AutoDock Vina` (`BHET` `-1.164` / `MHET` `-0.536 kcal/mol` for `MPNN_Design_3`).

---

## Key Verified Findings & Provenance

All heavy GPU experiments were executed on **Kaggle Tesla T4 GPUs** using **Hugging Face Hub streaming** (zero local dataset bloat), with raw JSON registries and logs archived under `reports/`.

| Research Capability | Method / Dataset | Verified Result | Detailed Report |
|---|---|---|---|
| **EC-Bench Scaling (`80k` HF Stream)** | `ESM-2 650M` vs. `35M` Centroid | `price-149` L4 wF1: `0.0274` &rarr; **`0.2461 [0.1756, 0.3146]`** | [REPRODUCIBILITY_REPORT.md](reports/REPRODUCIBILITY_REPORT.md) |
| **Calibrated Enzyme Gate** | Temperature Scaling (`T=0.45`) + Cosine Margin | **AUROC `0.9829`**, ECE `-63%`; `test_ec` L1 **`0.7650 → 0.9468`** | [EXTENSIONS_REPORT.md](reports/EXTENSIONS_REPORT.md) |
| **Catalytic Triad Recovery** | `WRiegs/Squidly` (`esm2_t36_3B_UR50D`) | **`9 / 9`** exact catalytic triad matches vs. UniProt (`170.2 s`) | [PART4_5_COMPLETION_REPORT.md](reports/PART4_5_COMPLETION_REPORT.md) |
| **PETase Cross-Family Holdout** | Leave-One-Family-Out (`ESM-2` + 3D) | **AUROC `0.96–1.00`**, **Brier `0.0878`** with 3D geometry | [PART4_5_COMPLETION_REPORT.md](reports/PART4_5_COMPLETION_REPORT.md) |
| ***Is*PETase vs. New-to-Nature** | `ESM-2 650M PLL` (`6EQE` vs. `EnzEngDB V6`) | *Is*PETase **`ρ = 0.8076`** vs. `EnzEngDB` (`n=36`) **`ρ = -0.1759`** | [PART9_EVALUATION_REPORT.md](reports/PART9_EVALUATION_REPORT.md) |
| **Large-Scale ProteinGym DMS** | `genbio-ai/ProteinGYM-DMS` (`30` assays, `n=3,600`) | Mean **`ρ = 0.2363`**, Mean **`Precision@10 = 0.4633`** (up to `0.80`) | [SOTA_AND_30ASSAY_REPORT.md](reports/SOTA_AND_30ASSAY_REPORT.md) |
| **Kinetics (`SaProt` + 3D Contacts)** | `petadex` (`n=434`, `186/186` 3D contact maps) | **Fused `3D+SaProt` MLP `ρ = 0.6211 [0.547, 0.684]`** (vs `0.598` `UniKP`, `0.594` `DLKcat`) | [SOTA_AND_30ASSAY_REPORT.md](reports/SOTA_AND_30ASSAY_REPORT.md) |
| **Low-Homology Identity Splits** | Catalytic `GxSxG ±8aa` + PhysChem MLP | Enzyme-Group **`0.5772`**, `70% ID` **`0.4991`**, `30% ID` **`0.2898–0.3757`** | [PART3_CATALYTIC_SPLITS_REPORT.md](reports/PART3_CATALYTIC_SPLITS_REPORT.md) |
| **Pocket Design & ESMFold Refold** | `ProteinMPNN` (`53` pocket, `237` fixed) + `esmfold_v1` | Pocket NLL `1.4309` &rarr; **`0.6913`**, **Triad CA-RMSD `0.095–0.113 Å`**, pLDDT `0.97–0.98` | [ESMFOLD_REFOLD_REPORT.md](reports/ESMFOLD_REFOLD_REPORT.md) |
| ***De Novo* Triad-Scaffolding** | `ProteinMPNN` (`3` triad fixed, `262` redesigned) | `47.9–49.4%` seq ID, **100% triad preserved (`0.0946–0.1407 Å`)** | [DENOVO_AND_VINA_REPORT.md](reports/DENOVO_AND_VINA_REPORT.md) |
| **`AutoDock Vina` (`BHET / MHET`)** | Rigid apo `ESMFold` docking (`20×20×20 Å` box) | **`MPNN_Design_3`: `-1.164 / -0.536 kcal/mol`** (only non-clashing fit) | [DENOVO_AND_VINA_REPORT.md](reports/DENOVO_AND_VINA_REPORT.md) |

---

## Important Comparison Tables

### A. Substrate-Conditioned Kinetics & Low-Homology Splits (`petadex`, `n=434`, `186/186` 3D Contact Maps)

| Holdout Split (Clusters) | Ridge | `DLKcat`-Attn | `UniKP`-Tree | `ESM-2 + 3D Contacts` | `SaProt-650M` MLP | **Fused `3D + SaProt + ESM-2` MLP** |
|---|---:|---:|---:|---:|---:|---:|
| **Enzyme-Group (`208`)** | `0.4582` | `0.5935` | `0.5976` | `0.5898` | `0.6163` | **`0.6211 [0.5468, 0.6843]`** |
| **70% Identity (`108`)** | `0.2507` | `0.4880` | `0.4661` | `0.4239` | **`0.4907`** | `0.4883` |
| **30% Identity (`89`)** | `0.2543` | `0.2336` | `0.2652` | `0.2729` | **`0.2734`** | `0.2725` |

### B. Pocket Redesign, *De Novo* Triad-Scaffolding & `AutoDock Vina` Docking

| Candidate | Design Scope | Seq ID vs. WT | Triad CA-RMSD | Mean / Triad pLDDT | `BHET` / `MHET` Vina (kcal/mol) |
|---|---|---:|---:|---:|---:|
| **`Native_WT` (`6EQE`)** | Reference | `100.0%` | `0.091 Å` | `0.96 / 0.98` | `+19.76 / +14.08` (apo clash) |
| **`MPNN_Design_1`** | `53` pocket (`237` fixed) | `50.94%` (pocket) | `0.095 Å` | `0.95 / 0.97` | `+19.82 / +15.64` (apo clash) |
| **`MPNN_Design_2`** | `53` pocket (`237` fixed) | `45.28%` (pocket) | `0.109 Å` | `0.96 / 0.98` | `+25.15 / +20.65` (apo clash) |
| **`MPNN_Design_3`** | `53` pocket (`237` fixed) | `45.28%` (pocket) | `0.113 Å` | `0.96 / 0.97` | **`-1.164 / -0.536` (Favorable)** |
| **`DeNovo_TriadScaffold_2`** | `262` scaffold (**`3` triad fixed**) | `47.92%` (full) | **`0.0946 Å`** | `0.923 / 0.943` | — |

---

## Interactive 3D Simulator (`docs/index.html`)

Hosted directly from `/docs` on `main` at **[https://atleekumaar.github.io/enzyMl/](https://atleekumaar.github.io/enzyMl/)**:

| Module | Interactive Capability | Key Controls & Features |
|---|---|---|
| **1. 3D Catalytic Pocket** | Inspect *Is*PETase (`6EQE`), LCC (`4EB0`), TfCut2 (`4CG1`) | Instant PDB cache, `Spectrum / B-Factor` modes, dashed Å distance-to-triad, theme-aware pocket surface |
| **2. Live Optimization Loop** | Catalytic-gated variant prioritization | `Triad Gate ON/OFF`, pocket weight slider (`1.00×–1.35×`), `R1 → R2` feedback, row-click 3D sync, CSV export |
| **3. Dual 3D Fold Comparison** | Native vs. `ProteinMPNN + ESMFold` Designs #1–#3 | Side-by-side spinning folds, `Triad / B-Factor / Pocket Diff` coloring, 53-site pocket jump selector |
| **4–6. Benchmarks & Abstention** | `EC-Bench`, `ProteinMPNN`, & Risk–Coverage | `test_ec` / `price-149` (`100%` vs `30%`), `ESM-2 35M vs 650M` tab, live Risk–Coverage threshold slider |
| **7–8. Kinetics & `434`-Row Scatter** | `petadex` (`0.6211`), `30/50/70%` splits, `ProteinGym` | Substrate dropdown (`BHET`, `pNP-*`, etc.), `MLP` vs `Ridge` overlay, `30`-assay DMS bar chart |
| **9–12. Docking, Pareto, Triage & *De Novo*** | `5XH3` `HEMT` docking, Evolution, Triage, `Vina` | Real-time `▶ Auto-Docking`, `▶ Auto-Play` Pareto, `1–290` scanner, `Vina` & *De Novo* RMSD explorer |

---

## Visual Summary (300 DPI Research Figures)

### 1. EC-Bench Homology Drop (`100%` vs. `30%` Identity & `price-149`)
![EC-Bench Homology Drop](reports/figures/fig1_ecbench_homology_drop.png)

### 2. Calibrated Enzyme Gate (`AUROC 0.9829`) & Selective Abstention
![Calibration and Abstention](reports/figures/fig2_calibration_and_abstention.png)

### 3. Sequence vs. 3D Structure Fusion (`Leave-One-Family-Out`)
![Sequence vs Structure Fusion](reports/figures/fig3_seq_struct_fusion.png)

### 4. Kinetics Benchmark (`SaProt + 3D Contacts`) & Low-Homology Identity Splits
![SOTA Kinetics and Identity Splits](reports/figures/fig4_sota_kinetics_and_splits.png)

### 5. `AutoDock Vina` (`BHET / MHET`) & *De Novo* Triad-Scaffolding (`ESMFold`)
![AutoDock Vina and De Novo Scaffolding](reports/figures/fig5_design_denovo_and_vina.png)

---

## Repository Structure & Local Verification

- `src/` — Modular Python package (`ecbench`, `gating`, `uncertainty`, `structure_features`, `fusion`, `bioremediation`, `mutation`, `design`, `optimization`, `evaluation`)
- `tests/` — CPU unit test suite (`19 passed in 21.22s`)
- `kaggle/` — Self-contained Kaggle T4 GPU + Hugging Face streaming scripts
- `reports/` — Raw Kaggle JSON registries, execution logs, 300 DPI figures, and experiment reports
- `docs/` — Technical documentation + GitHub Pages simulator (`docs/index.html`, `docs/data/part2_oof_predictions.json`)
- **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)** — Full step-by-step technical & scientific reference

```powershell
$env:PYTHONPATH="src"; pytest -q
```

## Attribution
- Upstream benchmark reference: `dsaeedeh/EC-Bench` (MIT License, Copyright 2025 Saeedeh Davoudi).
- Integrated open-source tools & datasets: `WRiegs/Squidly`, `dauparas/ProteinMPNN`, `facebook/esm2_t33_650M_UR50D`, `facebook/esmfold_v1`, `westlake-repl/SaProt_650M_AF2`, `petadex/petai-labels-kinetics`, `genbio-ai/ProteinGYM-DMS`, and `fhalab/EnzymeEngineeringDB`.
