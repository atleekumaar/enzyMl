# enzyMl — Complete Technical & Scientific Project Documentation

**Live 3D Simulator:** [https://atleekumaar.github.io/enzyMl/](https://atleekumaar.github.io/enzyMl/)  
**Repository:** [https://github.com/atleekumaar/enzyMl](https://github.com/atleekumaar/enzyMl)

This document provides a complete, step-by-step record of the **enzyMl** architecture, datasets, experimental protocols, raw registry paths, verified metrics, failure analyses, and interactive web simulator.

---

## 1. System Architecture & Compute Discipline

To keep local development lightweight while running large protein language models and structure predictors reproducibly:
- **Local CPU (`src/` & `tests/`):** Modular Python implementation (`ecbench`, `gating`, `uncertainty`, `structure_features`, `fusion`, `bioremediation`, `mutation`, `design`, `optimization`, `evaluation`) verified by `19` unit tests (`$env:PYTHONPATH="src"; pytest -q` → `19 passed in 21.22s`).
- **Cloud GPU (`kaggle/`):** All heavy workloads (`ESM-2 650M`, `Squidly 3B`, `SaProt 650M`, `ProteinMPNN`, `ESMFold`, `AutoDock Vina`) run on **Kaggle Tesla T4 GPUs** using **Hugging Face Hub streaming** (`streaming=True`) so no large datasets are stored locally.
- **Experiment Provenance (`reports/`):** Every Kaggle run saves a deterministic (`seed = 42`) JSON registry and full execution log under `reports/kaggle_*/`.

---

## 2. Benchmark Reproduction & ESM-2 Scaling

### 2.1 EC-Bench Homology Collapse
Reproducing `dsaeedeh/EC-Bench` Level-4 Weighted F1 across `test_ec` (`n=468`) and `price-149` (`n=149`) at `100%` vs. `30%` sequence-identity thresholds demonstrates severe homology sensitivity:
- `stacked`: `0.6390` (`test_ec 100%`) → `0.5243` (`test_ec 30%`) → `0.3121` (`price-149 100%`) → `0.1962` (`price-149 30%`).
- `deepectrans`: `0.1152` (`test_ec`) vs. `0.4270` (`price-149`).

### 2.2 Embedding Scale-Up (`80k` HF Stream)
Scaling centroid prototypes from `ESM-2 35M` to `ESM-2 650M` (`facebook/esm2_t33_650M_UR50D`) over an `80,000`-sequence Hugging Face stream improved `price-149` Level-4 Weighted F1 from `0.0274` to **`0.2461 [0.1756, 0.3146]`** ([REPRODUCIBILITY_REPORT.md](reports/REPRODUCIBILITY_REPORT.md)).

---

## 3. Calibrated Enzyme Screening & Selective Abstention

- **Enzyme vs. Non-Enzyme Gate:** Temperature scaling (`T = 0.45`) with cosine-margin scoring achieved **AUROC `0.9829`** and reduced Expected Calibration Error (ECE) by **`-63%`** ([EXTENSIONS_REPORT.md](reports/EXTENSIONS_REPORT.md)).
- **Risk–Coverage Abstention (`100% → 80% → 60% → 40% → 20%` coverage):**
  - `test_ec (n=468)` Level-1 Accuracy: `0.7650 → 0.7888 → 0.8505 → 0.8663 → 0.9468`
  - `price-149 (n=149)` Level-1 Accuracy: `0.7114 → 0.7899 → 0.8202 → 0.8500 → 0.8667`

---

## 4. Catalytic-Site Verification & Cross-Family PETase Holdout

- **Catalytic Triad Recovery (`WRiegs/Squidly`):** Running `Squidly` (`esm2_t36_3B_UR50D`) on curated PETase and control scaffolds recovered **`9 / 9` exact catalytic triad residues** matching UniProt Active Site annotations (`170.2 s`, [part4_5_registry.json](reports/kaggle_part4_5_v2/part4_5_registry.json)).
- **Leave-One-Family-Out PETase Classification:** Combining `ESM-2 650M` with AlphaFold 3D CA geometry achieved **AUROC `0.96–1.00`** and **Brier score `0.0878`** across unseen enzyme families ([PART4_5_COMPLETION_REPORT.md](reports/PART4_5_COMPLETION_REPORT.md)).

---

## 5. Mutation Effect Prediction & Large-Scale DMS

### 5.1 Natural *Is*PETase vs. New-to-Nature `EnzEngDB V6`
- ***Is*PETase (`6EQE`, `n=10` variants):** `ESM-2 650M` PLL combined with a hard catalytic-site gate (`Ser160`, `Asp206`, `His237`) reached **`Spearman ρ = 0.8076`**, penalizing triad knockouts (`S160A: -9.4014`, `H237A: -10.6875`, `D206A: -11.0903`) while prioritizing beneficial variants (`R280A: +1.4123`, `S238F: +0.2812`, `D186H`, `W159H`).
- **`EnzEngDB V6` (`n=36` variants, `15` scaffolds):** On non-natural directed-evolution substrates, zero-shot `ESM-2 650M` PLL failed with **`Spearman ρ = -0.1759 [-0.4399, +0.1443]`**, showing that evolutionary likelihood alone cannot predict non-natural substrate selectivity ([PART9_EVALUATION_REPORT.md](reports/PART9_EVALUATION_REPORT.md)).

### 5.2 30-Assay `ProteinGym` DMS Scale-Up (`3,600` Variants)
- **Script:** [proteingym_30_kaggle.py](kaggle/ec_bench_proteingym_30/proteingym_30_kaggle.py)
- **Registry:** [proteingym_30assay_registry.json](reports/kaggle_proteingym_30/proteingym_30assay_registry.json)
- Streamed `30` distinct assays (`120` variants each = **`3,600` variants**) from `genbio-ai/ProteinGYM-DMS` (`326.93 s`):
  - **Mean Spearman $\rho$:** **`0.2363`** (Median: `0.1163`)
  - **Mean Precision@10:** **`0.4633`** (reaching `0.70–0.80` on `len771` assays)

---

## 6. Substrate-Conditioned Kinetics, 3D Contact Maps & Low-Homology Splits

**Dataset:** `petadex/petai-labels-kinetics` (`source_table`, `434` experimental $\log_{10}(k_{\text{cat}}/K_m)$ rows, `208` enzyme names, `186` unique sequences).

### 6.1 Linear vs. Trainable Cross-Modal Progression
- Sequence-only `ESM-2 650M`: `ρ = 0.3209`
- `ESM-2 + SMILES` Ridge: `ρ = 0.3677 [0.275, 0.459]`
- `ESM-2 + Morgan FP` Ridge: `ρ = 0.4148 [0.3184, 0.5030]`
- **Trainable `CrossModalMLP` (`ESM-2 + Morgan`):** **`ρ = 0.5776 [0.4975, 0.6467]`** ([PART2_TRAINABLE_KINETICS_REPORT.md](reports/PART2_TRAINABLE_KINETICS_REPORT.md); `434` OOF predictions saved in [part2_oof_predictions.json](docs/data/part2_oof_predictions.json)).

### 6.2 `186/186` 3D Contact Maps & Pretrained `SaProt-650M` Benchmark
- **Script:** [run_3d_contacts_and_saprot.py](kaggle/ec_bench_3d_saprot/run_3d_contacts_and_saprot.py) (`91.67 s`)
- **Registry:** [contacts_3d_saprot_registry.json](reports/kaggle_3d_saprot/contacts_3d_saprot_registry.json)
- Extracted `8-D` 3D contact-map descriptors for **`186 / 186` (`100%`)** unique sequences via `ESM-2` `predict_contacts` (`attn_implementation="eager"`) + `GxSxG` catalytic neighborhood (`165 / 186` motif hits = `88.7%`), and benchmarked against off-the-shelf **`westlake-repl/SaProt_650M_AF2`**, **`UniKP`-Style Tree Ensemble (`ExtraTrees + HistGradientBoosting`)**, and **`DLKcat`-Style Multi-Head Cross-Attention**:

| Holdout Split (Clusters) | Ridge | `DLKcat`-Attn | `UniKP`-Tree | `ESM-2 + 3D Contacts` | `SaProt-650M` MLP | **Fused `3D + SaProt + ESM-2` MLP** |
|---|---:|---:|---:|---:|---:|---:|
| **Enzyme-Group (`208`)** | `0.4582` | `0.5935` | `0.5976` | `0.5898` | `0.6163` | **`0.6211 [0.5468, 0.6843]`** |
| **70% Identity (`108`)** | `0.2507` | `0.4880` | `0.4661` | `0.4239` | **`0.4907`** | `0.4883` |
| **30% Identity (`89`)** | `0.2543` | `0.2336` | `0.2652` | `0.2729` | **`0.2734`** | `0.2725` |

### 6.3 Catalytic-Window (`GxSxG ±8aa`) + `30% / 50% / 70%` Identity Splits
In [PART3_CATALYTIC_SPLITS_REPORT.md](reports/PART3_CATALYTIC_SPLITS_REPORT.md), adding `GxSxG ±8aa` catalytic-window pooling + `RDKit` physicochemical descriptors improved 5-fold `30%` low-homology generalization from `0.2944` (Ridge) to **`0.3757 [0.2884, 0.4596]`**, while exposing how enzyme-name grouping (`0.5772`) overestimates generalization relative to `50%` (`0.2530`) and `70%` (`0.4043`) sequence-identity cluster holdouts.

---

## 7. Active-Site-Preserving Design, *De Novo* Scaffolding & `AutoDock Vina`

### 7.1 `ProteinMPNN` Pocket Redesign + `ESMFold` Refolding
- Fixing `237` scaffold/triad residues and redesigning `53` pocket positions (`4–12 Å`) lowered `ProteinMPNN` pocket NLL from **`1.4309`** (Native) to **`0.6913–0.7327`** with **100%** triad preservation ([PART6_8_COMPLETION_REPORT.md](reports/PART6_8_COMPLETION_REPORT.md)).
- Refolding the top 3 designs with `facebook/esmfold_v1` yielded **Triad CA-RMSD `0.095–0.113 Å`** and **pocket pLDDT `0.97–0.98`** ([ESMFOLD_REFOLD_REPORT.md](reports/ESMFOLD_REFOLD_REPORT.md)).

### 7.2 *De Novo* Triad-Only Scaffolding (`262 / 265` Redesigned)
- **Script:** [run_denovo_scaffold.py](kaggle/ec_bench_denovo_scaffold/run_denovo_scaffold.py) (`155.19 s`)
- **Registry:** [denovo_scaffold_registry.json](reports/kaggle_denovo_scaffold/denovo_scaffold_registry.json)
- Fixing **only the 3 catalytic triad residues** (`Ser160-Asp206-His237`) and redesigning all `262` remaining positions produced scaffolds at `47.92–49.43%` sequence identity vs. WT with **100% triad preservation**, `mean pLDDT 0.9138–0.9230`, `triad pLDDT 0.9300–0.9486`, and **`Triad CA-RMSD 0.0946–0.1407 Å`**.

### 7.3 Quantitative `AutoDock Vina` Docking (`BHET` & `MHET`)
- **Script:** [run_vina_docking.py](kaggle/ec_bench_vina_docking/run_vina_docking.py) (`459.87 s`)
- **Registry:** [vina_docking_registry.json](reports/kaggle_vina/vina_docking_registry.json)
- Docking `BHET` and `MHET` into `20×20×20 Å` boxes centered on `Ser160-Asp206-His237` across `ESMFold`-refolded receptors:
  - `Native_WT`: `+19.76` / `+14.08 kcal/mol` (rigid apo steric clash)
  - `MPNN_Design_1`: `+19.82` / `+15.64 kcal/mol`
  - `MPNN_Design_2`: `+25.15` / `+20.65 kcal/mol`
  - **`MPNN_Design_3`:** **`-1.164`** / **`-0.536 kcal/mol`** (only favorable, non-clashing fit)

---

## 8. Interactive 12-Module Web Simulator (`docs/index.html`)

Deployed at **[https://atleekumaar.github.io/enzyMl/](https://atleekumaar.github.io/enzyMl/)**:
1. **3D Catalytic Pocket & Mutation Simulator:** Cached PDB loading (`6EQE`, `4EB0`, `4CG1`), `Spectrum / B-Factor` modes, theme-aware pocket surfaces, and dashed distance-to-triad Å overlays.
2. **Catalytic-Gated Optimization Loop:** Live gate toggle, pocket proximity weight slider, `R1 → R2` feedback, table row-click 3D sync, and CSV export.
3. **Side-by-Side Dual 3D Fold Comparison:** Native vs. `ProteinMPNN + ESMFold` Designs #1–#3 with `Triad / B-Factor / Pocket Diff` coloring and compact 53-site jump selector.
4. **ProteinMPNN & *De Novo* Design Summary**
5. **EC-Bench Level-4 Weighted F1 + `35M vs 650M` Scaling Tab**
6. **Selective Abstention Risk–Coverage Explorer (`Gate AUROC 0.9829`, `ECE -63%`)**
7. **SOTA Kinetics (`0.6211`), `30%/50%/70%` Splits & `30`-Assay ProteinGym Explorer**
8. **434-Row Cross-Modal Kinetics Scatter Explorer** (`part2_oof_predictions.json` with substrate filter)
9. **`5XH3` In-Place 3D PET-Analog (`HEMT`) Auto-Docking Simulator**
10. **Directed Evolution Pareto Frontier Simulator (`▶ Auto-Play`)**
11. **Instant Mutant Triage & Abstention Scanner (`1–290` validation + `Inspect in 3D`)**
12. ***De Novo* Triad-Scaffolding & `AutoDock Vina` Binding Explorer**
