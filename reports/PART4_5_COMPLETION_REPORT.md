# Parts 2, 4, and 5 Completion Report

**Kaggle Kernel:** `atulshukla2072/aithyra-part4-5-squidly-petase` (v2)  
**Hardware:** Kaggle Tesla T4 GPU (`15.64 GB` VRAM), `seed = 42`, runtime `170.16s`  
**Raw Registry:** `reports/kaggle_part4_5_v2/part4_5_registry.json`

---

## 1. Part 2 — Baseline Integration
- Documented all 10 baseline tools/resources in `docs/BASELINE_INTEGRATION_REPORT.md` (`EC-Bench`, `Squidly`, `Enzyme-tk`, `LevSeq`, `EnzymeEngineeringDB`, `ESM-2/3`, `ProteinMPNN`, `RFdiffusion`, `AlphaFold/ESMFold`, `DeepFRI`), including licenses, compute requirements, and non-duplication boundaries.

---

## 2. Part 4 — Module A: Substrate-Aware PETase & Cross-Family Holdout
- Curated `13` verified UniProtKB records (`data/pet_hydrolase_benchmark.csv`) separating `positive` (`6` PETases across `Type-IIb PETase` and `Type-I Cutinase`), `negative` (`5` confirmed non-PET-active controls), and `unknown` (`2` untested hydrolases, excluded from supervised labels).
- Evaluated **Leave-One-Family-Out** generalization (`src/bioremediation/pet_benchmark.py`) comparing `ESM-2 650M` (`sequence`), AlphaFold 14-D CA (`structure`), and `fused`:

| Held-Out Family | Mode | `n_pos / n_neg` | AUROC | AUPRC | Brier Score |
|---|---|---:|---:|---:|---:|
| **Type-IIb PETase** | `sequence` | 1 / 5 | 1.0000 | 1.0000 | 0.0002 |
| **Type-IIb PETase** | `structure` | 1 / 5 | 1.0000 | 1.0000 | 0.1382 |
| **Type-IIb PETase** | `fused` | 1 / 5 | 1.0000 | 1.0000 | 0.0002 |
| **Type-I Cutinase** | `sequence` | 5 / 5 | 0.9600 | 0.9667 | 0.1006 |
| **Type-I Cutinase** | `structure` | 5 / 5 | 0.9600 | 0.9667 | **0.0878** |
| **Type-I Cutinase** | `fused` | 5 / 5 | 0.9600 | 0.9667 | 0.0999 |

---

## 3. Part 5 — Module B: `Squidly` (`esm2_t36_3B_UR50D`) Catalytic Residue Analysis
- Executed `squidly install` + `squidly run ... esm2_t36_3B_UR50D` cleanly (`run_rc = 0`, `run_ok = True`) on Tesla T4.
- **9 / 9** enzymes with UniProt `Active site` annotations achieved **100% exact catalytic triad recovery** (converting Squidly's 0-based indices to 1-based):

| UniProt ID | Enzyme | Squidly 3B (1-based) | UniProt Active Sites | Exact Match |
|---|---|---|---|---|
| `A0A0K8P6T7` | *Is*PETase | `[160, 206, 237]` | `[160, 206, 237]` | **True** |
| `G9BY57` | LCC | `[165, 210, 242]` | `[165, 210, 242]` | **True** |
| `Q6A0I4` | TfCut2 | `[170, 216, 248]` | `[170, 216, 248]` | **True** |
| `E5BBQ3` | Thc_Cut1 | `[170, 216, 248]` | `[170, 216, 248]` | **True** |
| `D4Q9N1` | Cut190 | `[165, 211, 243]` | `[165, 211, 243]` | **True** |
| `Q76I93` | Tfu_0883 (TfCut1) | `[]` | `[]` | *UniProt missing / Squidly abstained* |
| `P00590` | Pancreatic lipase (PNLIP) | `[136, 191, 204]` | `[136, 191, 204]` | **True** |
| `P22088` | Carboxylesterase | `[131, 308, 330]` | `[131, 308, 330]` | **True** |
| `P07882` | Acetylcholinesterase | `[214, 340, 455]` | `[214, 340, 455]` | **True** |
| `P00760` | Trypsin | `[63, 107, 200]` | `[63, 107, 200]` | **True** |
