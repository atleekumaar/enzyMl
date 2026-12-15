# Existing Implementation Audit (`enzyMl`)

**Audited Repository:** `https://github.com/atleekumaar/enzyMl`  
**Audit Date:** 2026-12-16  
**Scope:** `README.md`, `docs/`, `src/`, `scripts/`, `tests/`, `kaggle/`, `reports/` (excluding unmodified upstream `external/EC-Bench/`).

---

## 1. Module-by-Module Implementation Audit

| Component / File | Real vs. Doc-Only | Reproducible? | Config / Seed? | Raw Logs & Predictions? | Independently Verifiable? | Data & Licenses Documented? | Tests? |
|---|---|---|---|---|---|---|---|
| `src/ecbench/metrics.py` | **Real** | Yes (CPU, deterministic) | N/A (pure metric fn) | Yes (`reports/bundled_baseline_*.csv`) | Yes (re-run 17.48s) | Yes (`external/EC-Bench` MIT) | Yes (`tests/test_metrics.py`, 2 tests pass) |
| `src/ecbench/stats.py` | **Real** | Yes (CPU, `seed=42`) | `n_boot=1000, seed=42` | Yes (`reports/step1_bootstrap_ci_level4.csv`, `step1_mcnemar_vs_blastp.csv`) | Yes (re-run 993.36s) | Yes | Yes (`tests/test_stats.py`, 1 test passes) |
| `src/ecbench/preprocessing.py` | **Real (minimal utility)** | Yes (2 helper fns) | N/A | N/A | Yes (code inspection) | Yes | **No dedicated unit test** |
| `src/gating/enzyme_classifier.py` | **Real** | Yes (CPU/Kaggle GPU) | `seed=42`, `C=1.0`, `T` grid | Yes (`reports/kaggle_extensions_v2/kaggle_extensions_registry.json`) | Yes (`test_extensions.py` + Kaggle log) | UniProt reviewed non-enzymes (needs explicit manifest) | Yes (`tests/test_extensions.py`) |
| `src/uncertainty/calibration.py` | **Real** | Yes (CPU/Kaggle GPU) | Quantiles `[0..0.8]` | Yes (`kaggle_extensions_v2`) | Yes | Yes (`test_ec`, `price-149`) | Yes (`tests/test_extensions.py`) |
| `src/structure_features/contact_graph.py` | **Real (14-D global CA)** | Yes | Fixed `FEATURE_DIM=14` | Yes (`kaggle_extensions_v2`) | Yes | AlphaFold DB (`v6`/`v4`) | Yes (`tests/test_extensions.py`) |
| `src/fusion/seq_struct_fusion.py` | **Real (linear probe)** | Yes | `C=2.0, seed=42` | Yes (`kaggle_extensions_v2`) | Yes | Yes (`n=99` subset) | Yes (`tests/test_extensions.py`) |
| `src/bioremediation/pet_hydrolase.py` | **Minimal prototype only** | Yes (6-protein regex check) | Hardcoded 6-entry tuple | Yes (`ablation4_pet_panel` in `kaggle_extensions_v2`) | Yes | Literature DOIs/papers named in strings; **no full dataset** | Yes (1 regex test in `test_extensions.py`) |
| `scripts/verify_bundled_baselines.py` | **Real** | Yes | CLI/hardcoded paths | Yes (`verify_bundled_baselines_meta.json`) | Yes | Yes | Covered via `metrics.py` |
| `scripts/run_step1_statistical_audit.py` | **Real** | Yes | `seed=42, n_boot=1000` | Yes (`step1_*.csv`) | Yes | Yes | Covered via `stats.py` |
| `scripts/generate_paper_figures.py` | **Real** | Yes | Outputs `reports/figures/*.png` | Yes (3 PNGs present) | Yes | N/A | No |
| `kaggle/ec_bench_kaggle/` | **Real (executed v6)** | Yes (Kaggle T4) | `seed=42` | Yes (`reports/kaggle_phase_b_v6/`) | Yes | `DanielHesslow/SwissProt-EC` | No |
| `kaggle/ec_bench_step1/` | **Real (executed v1)** | Yes (Kaggle T4) | `seed=42, max_samples=80000` | Yes (`reports/kaggle_step1_650m/`) | Yes | `DanielHesslow/SwissProt-EC` | No |
| `kaggle/ec_bench_extensions/` | **Real (executed v2)** | Yes (Kaggle T4) | `seed=42` | Yes (`reports/kaggle_extensions_v2/`) | Yes | HF + UniProt + AlphaFold | No |
| `docs/MODULAR_ARCHITECTURE.md` | **Design doc** (`plm_embeddings/`, `reaction_analysis/`, `engineering/`, `evaluation/` **not yet implemented**) | N/A | N/A | N/A | N/A | N/A | N/A |

---

## 2. Mapping Against Proposed AITHYRA Modules (Parts 4–8)

| Proposed Module | Current Status in `enzyMl` | Gap to Target |
|---|---|---|
| **Module A: Substrate-Aware Enzyme Analysis (PETase)** | **~10% exists** (`pet_hydrolase.py` has 6-protein panel + `GxSxG` regex) | Missing PAZy/PlasticDB dataset curation, negative controls with assay provenance, substrate representations, family-level splits, and structure vs. sequence comparison on PETases |
| **Module B: Catalytic Residue & Mechanistic Analysis (Squidly)** | **0% exists** | No `Squidly` integration, no M-CSA catalytic site annotations, no active-site geometry or residue-level uncertainty |
| **Module C: Mutation Effect Prediction (LevSeq / EnzEngDB)** | **0% exists** | No single-substitution generator, no LevSeq/EnzEngDB data loader, no ESM-2 masked marginal likelihood scoring, no stability vs. activity separation |
| **Module D: Protein Sequence Design (ProteinMPNN / ESM-3 / RFdiffusion)** | **0% exists** | Not implemented (deferred until mutation effect & catalytic constraints are validated) |
| **Module E: Iterative AI Optimization Loop** | **0% exists** | Not implemented |

---

## 3. Unit Test Verification (Run on 2026-12-16)
Executed all 7 existing unit tests locally on CPU:
- `test_metrics.py` (2 tests): **PASS**
- `test_stats.py` (1 test): **PASS**
- `test_extensions.py` (4 tests): **PASS**
- **Gap:** `src/ecbench/preprocessing.py` has no unit test; `scripts/` and `kaggle/` have no smoke tests; `pytest` is not configured with a `pyproject.toml`.
