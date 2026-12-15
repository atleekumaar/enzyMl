# EC-Bench Phase C–F Extensions Report (Kaggle Tesla T4 GPU)

**Kernel:** `atulshukla2072/ec-bench-phase-c-f-extensions` (v2)  
**Hardware:** Kaggle Tesla T4 GPU, seed `42`, total runtime `149.9s`  
**Backbone:** `facebook/esm2_t12_35M_UR50D` (`fp16`) + Hugging Face `DanielHesslow/SwissProt-EC` + UniProt reviewed non-enzymes + AlphaFold DB (`v6`/`v4`)  
**Raw Registry:** `reports/kaggle_extensions_v2/kaggle_extensions_registry.json`

---

## 1. Ablation 1 — Calibrated Enzyme / Non-Enzyme Gate (Gap C2)
Evaluated on `n_test = 225` (reviewed Swiss-Prot enzymes vs. reviewed non-catalytic proteins lacking EC & `GO:0003824`):
- **AUROC:** `0.9829`
- **AUPRC:** `0.9908`
- **ECE (Uncalibrated -> Temperature-Scaled, `T = 0.45`):** `0.1325` -> **`0.0487`** (63.2% reduction)
- **Brier Score (Calibrated):** `0.0530`
- **False Discovery Rate (`threshold = 0.5`):** `0.0296` (2.96%)

## 2. Ablation 2 — Uncertainty-Aware Selective Abstention (Gap C4)
Using cosine-margin uncertainty (`top_sim - second_sim`) on frozen ESM-2 centroids:

| Coverage | `test_ec` (n=468) L1 Acc | `price_149` (n=149) L1 Acc |
|---:|---:|---:|
| **100%** | 0.7650 | 0.7114 |
| **80%** | 0.7888 | 0.7899 |
| **60%** | 0.8505 | 0.8202 |
| **40%** | 0.8663 | 0.8500 |
| **20%** | **0.9468** | **0.8667** |

## 3. Ablation 3 — Sequence vs. AlphaFold 3D Structure vs. Fusion (Gap C5)
5-fold stratified CV on `test_ec` subset with AlphaFold PDBs (`n = 99`):
- **Structure-only (14-D CA contact/pLDDT):** `0.4749 ± 0.1412` wF1
- **Sequence-only (ESM-2 35M):** `0.6982 ± 0.1301` wF1
- **Concatenated Fusion:** `0.6871 ± 0.1110` wF1
- *Scientific Insight:* Global 14-D CA contact histograms carry real fold signal (`0.4749` wF1) and reduce CV variance (`0.111` vs `0.130`), but simple global concatenation does not outperform ESM-2—demonstrating that **residue-level active-site / pocket graph representations** (rather than global contact histograms) are required for structure to improve EC prediction.

## 4. Ablation 4 — PET-Hydrolase Panel Guardrail (Phase E)
All 4 experimentally verified PETases (`A0A0K8P6T7` *Is*PETase, `G9BY57` LCC, `Q6A0I4` TfCut2, `E5BBQ3` Thc_Cut1) and both non-PET-active negative controls (`P00590` Lipase, `P22088` Esterase) carry the `GxSxG` nucleophilic elbow—confirming that catalytic motif or EC class alone is insufficient for PET-degradation screening.

## 5. Phase 2 (AITHYRA Alignment) — PETase Mutation Prioritization (`ESM-2 650M`)
**Kernel:** `atulshukla2072/ec-bench-petase-mutation-benchmark` (v1, Kaggle Tesla T4, `29.63s`, `facebook/esm2_t33_650M_UR50D`)  
**Raw Registry:** `reports/kaggle_petase_mutation_v1/petase_mutation_registry.json`

- **Overall Ranking (`n = 12` curated *Is*PETase & LCC variants):**
  - Raw `ESM-2 650M` PLL: Spearman $\rho = 0.5141$, Precision@5 = `0.80`
  - Catalytic-Site + 3D Pocket Constrained: Spearman $\rho = 0.5141$, Precision@5 = `0.80`
- **Key Findings:**
  1. **100% Catalytic Triad Knockout Rejection:** All 6 triad knockouts (`IsPETase` `S160A`, `D206A`, `H237A`; `LCC` `S165A`, `D210A`, `H242A`) were flagged and abstained (`-19.27` to `-22.12`).
  2. **Second-Shell Pocket Boost:** `IsPETase_ThermoPETase` (`-2.8594 -> -1.8594`), `IsPETase_FastPETase` (`-4.2854 -> -2.7854`), and `LCC_ICCG` (`-23.1851 -> -21.6851`) received consistent second-shell (`5–15 Å`, pLDDT $\ge 70$) boosts.
  3. **Flanking-Residue Lesson (`IsPETase_DoubleMut` `W159H;S238F`):** A hard 5-residue `GxSxG` motif gate falsely abstained on `W159H` (the `X` flanking position used to tune substrate cleft geometry), demonstrating that **only exact catalytic triad residues** (e.g., via `Squidly` per-residue probabilities) should be strictly gated rather than the full 5-mer motif.
