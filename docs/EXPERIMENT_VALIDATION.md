# Experiment Validation Report

This document audits all reported numbers in `README.md`, `reports/REPRODUCIBILITY_REPORT.md`, and `reports/EXTENSIONS_REPORT.md` against raw logs and JSON registries on disk.

---

## 1. Local CPU Verification Runs

| Experiment | Script | Raw Outputs | Verification Status |
|---|---|---|---|
| **Bundled EC-Bench Metrics** | `scripts/verify_bundled_baselines.py` | `reports/bundled_baseline_metrics.csv`, `reports/bundled_baseline_agreement.csv`, `reports/verify_bundled_baselines_meta.json` | **Verified** — exact match to `external/EC-Bench/data/results_*.csv` across all 4 splits & 4 EC levels (`17.48s`) |
| **Step 1 Bootstrap CIs & McNemar** | `scripts/run_step1_statistical_audit.py` | `reports/step1_bootstrap_ci_level4.csv`, `reports/step1_mcnemar_vs_blastp.csv` | **Verified** — 1,000-resample bootstrap (`seed=42`) & McNemar exact match (`993.36s`) |

---

## 2. Kaggle GPU Runs (Raw Registries & Logs Audited)

| Run | Kernel & Version | Hardware & Seed | Raw Artifacts | Key Verified Metrics | Scientific Caveats / Limitations |
|---|---|---|---|---|---|
| **Phase B `35M` Baseline** | `atulshukla2072/ec-bench-phase-b-repro` (v6) | Tesla T4 (15.64 GB), `seed=42`, `330.37s` train | `reports/kaggle_phase_b_v6/kaggle_repro_registry.json` + `.log` | `test_ec` L1/L4 wF1: `0.8262 / 0.0925`; `price_149` L1/L4: `0.7983 / 0.0274` | `25,000` HF stream subset (`2,332` EC classes); no 30% MMseqs2 clustering applied to HF train stream |
| **Step 1 `650M` Baseline** | `atulshukla2072/ec-bench-step1-baselines` (v1) | Tesla T4, `seed=42`, `4279.81s` train, `4.86 GB` VRAM | `reports/kaggle_step1_650m/step1_baselines_registry.json` + `.log` | `test_ec` L1/L4 wF1: `0.7939 / 0.1009`; `price_149` L1/L4: `0.8532 / 0.2461 [0.1756, 0.3146]` | `80,000` HF stream (`3,548` EC classes); zero ID/seq overlap with eval sets, but no 30% homology filtering on HF train |
| **Phase C–F Extensions** | `atulshukla2072/ec-bench-phase-c-f-extensions` (v2) | Tesla T4, `seed=42`, `149.9s` total | `reports/kaggle_extensions_v2/kaggle_extensions_registry.json` + `.log` | **Gate (`n=225`):** AUROC `0.9829`, ECE `0.1325->0.0487`, FDR `2.96%`. **Abstention:** `test_ec` L1 `0.765->0.947`. **Fusion (`n=99`):** Seq `0.6982`, Struct `0.4749`, Fused `0.6871` | Small sample sizes (`n=225` gate, `n=99` fusion 5-fold CV); `35M` backbone; global 14-D CA features only; PET panel is `n=6` motif check only |

---

## 3. Integrity Summary
- **No fabricated numbers found:** Every metric in `README.md`, `REPRODUCIBILITY_REPORT.md`, and `EXTENSIONS_REPORT.md` traces directly to a saved CSV/JSON artifact and `.log` file in `reports/`.
- **Important Overstatement Guardrails:**
  1. The `n=225` enzyme gate and `n=99` structure fusion are **proof-of-concept ablations** on `ESM-2 35M`, not family-holdout benchmarks.
  2. `ablation4_pet_panel` (`n=6`) only demonstrates that `GxSxG` is non-discriminative; `enzyMl` does **not** yet have a trained PETase predictor or mutation-effect predictor.
