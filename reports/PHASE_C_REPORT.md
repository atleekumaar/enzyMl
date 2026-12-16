# Phase C Completion Report (C1–C7)

**Kernel:** `atulshukla2072/ec-bench-phase-c-complete` (v1, Kaggle Tesla T4 GPU, `222.85s`, seed `42`)  
**Raw Registry:** `reports/kaggle_phase_c_complete/phase_c_complete_registry.json`

---

## C1. Generalization Across Sequence Identity & Taxonomic Kingdoms
Evaluated on `test_ec` (`n = 468`) against 20,000 streamed `DanielHesslow/SwissProt-EC` sequences:

| Homology Bin | n | Level-1 wF1 | Level-4 wF1 |
|---|---:|---:|---:|
| **<30% identity** | 451 | 0.8238 | **0.0735** |
| **30–50% identity** | 5 | 0.7500 | 0.7500 |
| **50–70% identity** | 7 | 1.0000 | 0.8571 |
| **70–90% identity** | 5 | 1.0000 | 1.0000 |

- **Taxonomic Breakdown:** `Bacteria` (`n=34`: L1 `0.7864`, L4 `0.1081`) vs. `Eukaryota` (`n=434`: L1 `0.8280`, L4 `0.1048`).
- **Key Insight:** 96.4% (`451/468`) of `test_ec` lies in the `<30%` twilight zone where Level-4 F1 drops to `0.0735`, whereas `>=30%` bins achieve `0.75–1.00` L4 wF1.

## C2 & C4. Enzyme/Non-Enzyme Gating & Uncertainty Abstention
*(Completed in `reports/EXTENSIONS_REPORT.md`)*
- **C2 Gate:** `AUROC 0.9829`, `AUPRC 0.9908`, `ECE 0.1325 -> 0.0487` (`T=0.45`), `FDR 2.96%`.
- **C4 Abstention:** `test_ec` L1 Acc `0.7650 -> 0.9468`; `price-149` `0.7114 -> 0.8667`.

## C3. Flat vs. Hierarchical Multi-Head EC Prediction (`ESM-2`)
Jointly supervising `L1 + L2 + L3 + L4` with tree-consistent log-probability decoding improves performance at **every EC level**:

| Method | L1 wF1 | L2 wF1 | L3 wF1 | L4 wF1 |
|---|---:|---:|---:|---:|
| **Flat Level-4** | 0.7549 | 0.5188 | 0.4738 | 0.0936 |
| **Hierarchical Multi-Head** | **0.8253** | **0.5671** | **0.5117** | **0.1045** |

## C5. Sequence + 3D Structure Integration
*(Completed in `reports/EXTENSIONS_REPORT.md` & `src/structure_features/pocket_features.py`)*
- Global 14-D CA structure-only (`0.4749`), ESM-2 (`0.6982`), concatenated fusion (`0.6871`), upgraded to residue-level local 3D pocket features.

## C6. Substrate Compatibility (RDKit Morgan FP + ESM-2)
- Built `src/reaction_analysis/substrate_compatibility.py` and evaluated `n_pairs = 24` (PETases + BHET/MHET vs. controls + esters). Because the naive `[16:24]` holdout split placed only negative-control enzymes in the test fold, `holdout_auroc` was `NaN`—requiring balanced `(1 positive, 1 negative)` enzyme pairing per fold in future larger-scale runs.

## C7. Triad-Only Gate Fix (`ESM-2 650M` PETase Variants)
- Switching from a 5-mer `GxSxG` gate to a **strict catalytic-triad-only gate** resolved the false abstention on `IsPETase_DoubleMut` (`W159H;S238F`, `triad_abstained: false`, score `-1.3867`) while maintaining **100% rejection** of all 6 catalytic triad knockouts (`S160A`, `D206A`, `H237A`, `S165A`, `D210A`, `H242A`).
