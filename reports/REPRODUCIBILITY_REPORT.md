# EC-Bench Phase B Reproducibility Report (Stage B1 — Bundled Baseline Verification)

**Date:** 2026-12-15  
**Upstream Reference:** `dsaeedeh/EC-Bench` commit `5e98a2c632c6644f06975229ededbd09f4866809`  
**Verification Script:** `scripts/verify_bundled_baselines.py`  
**Output Artifacts:**
- `reports/bundled_baseline_metrics.csv` (all 4 EC levels, weighted & macro F1/Precision/Recall, Coverage)
- `reports/bundled_baseline_agreement.csv` (Task 2 strict-majority agreement counts)
- `reports/bundled_level4_weighted_f1_summary.csv`
- `reports/verify_bundled_baselines_meta.json`

---

## 1. Re-verified Level-4 Weighted F1 (Exact EC Number Prediction)

Computed directly from `external/EC-Bench/data/results_{test,price_149}_{100,30}_go_3.csv` using `src/ecbench/metrics.py`:

| Model / Ensemble | `test_100` (n=468) | `test_30` (n=468) | `price149_100` (n=149) | `price149_30` (n=149) |
|---|---:|---:|---:|---:|
| **blastp** | 0.5023 | 0.4302 | 0.2526 | 0.2197 |
| **catfam** | 0.0742 | 0.0742 | 0.0000 | 0.0000 |
| **clean-supcon** | 0.2508 | 0.1890 | 0.4059 | 0.3298 |
| **clean-triplet** | — | — | 0.3568 | 0.2929 |
| **deepec** | 0.1269 | 0.1269 | 0.0961 | 0.0961 |
| **deepectransformer-learnt** | 0.1152 | 0.1152 | **0.4270** | **0.4270** |
| **deepectransformer-regular** | 0.0952 | 0.0952 | 0.3244 | 0.3244 |
| **ecpred** | 0.2728 | 0.2728 | 0.0197 | 0.0197 |
| **ecrecer** | 0.3592 | 0.3467 | 0.0487 | 0.0399 |
| **enzbert-learnt** | 0.4745 | 0.4631 | 0.2689 | 0.3223 |
| **enzbert-regular** | 0.4683 | 0.4588 | 0.2407 | 0.2637 |
| **proteinbert-learnt** | 0.4142 | 0.3078 | 0.3146 | 0.2998 |
| **proteinbert-regular** | 0.3941 | 0.2855 | 0.2506 | 0.2127 |
| **priam** | 0.0990 | 0.0990 | 0.0484 | 0.0484 |
| **majority-voting-learnt** | 0.5147 | 0.4620 | 0.3598 | 0.3164 |
| **majority-voting-regular** | 0.5077 | 0.4638 | 0.2761 | 0.2603 |
| **stacked** | **0.6390** | **0.5243** | 0.3121 | 0.1962 |

### Key Empirical Observations
1. **Homology Collapse vs. Pretrained Models:** On `test_ec` (468 Swiss-Prot 2023-01 proteins), `stacked` (0.6390 -> 0.5243) and `blastp` (0.5023 -> 0.4302) drop sharply when moving from 100% to 30% identity, while `enzbert-learnt` (0.4745 -> 0.4631) is much more stable.
2. **Price-149 Inversion:** On `price-149` (challenging, low-homology/novel enzymes), `deepectransformer-learnt` (0.4270) and `clean-supcon` (0.4059 / 0.3298) outperform `stacked` (0.3121 / 0.1962) and `blastp` (0.2526 / 0.2197).
3. **Static Pretrained Baselines:** `catfam`, `deepec`, `ecpred`, `priam`, and `deepectransformer` show identical scores between `100` and `30` splits because they were evaluated using their fixed upstream checkpoints rather than retrained on the `cluster-30` vs. `cluster-100` splits.

---

## 2. Kaggle GPU & Hugging Face Streaming Execution (Stage B2/B3)
Executed `atulshukla2072/ec-bench-phase-b-repro` (v6) on **Kaggle Tesla T4 GPU** (15.64 GB VRAM, Python 3.13.16, seed `42`), streaming 25,000 non-overlapping enzymes from `DanielHesslow/SwissProt-EC` (2,332 4-level EC classes; zero ID/sequence overlap with `test_ec` or `price-149`).

- **Script:** `kaggle/ec_bench_kaggle/ec_bench_repro_kaggle.py`
- **Artifacts:** `reports/kaggle_phase_b_v6/kaggle_repro_registry.json`, `reports/kaggle_phase_b_v6/ec-bench-phase-b-repro.log`
- **Model:** Frozen `facebook/esm2_t12_35M_UR50D` (`fp16`, mean-pooled cosine nearest-centroid retrieval)
- **Resource Footprint:** `330.37s` train embedding (`1.53 GB` peak VRAM, `72.2 MB` peak RAM); `8.6s` (`test_ec`) / `3.13s` (`price_149`) eval.

| Split | Level 1 wF1 | Level 2 wF1 | Level 3 wF1 | Level 4 wF1 | Coverage |
|---|---:|---:|---:|---:|---:|
| **`test_ec` (n=468)** | 0.8262 | 0.5583 | 0.5026 | 0.0925 | 100.0% |
| **`price_149` (n=149)** | 0.7983 | 0.6788 | 0.6525 | 0.0274 | 100.0% |

### Scientific Takeaway
Frozen ESM-2 (35M) nearest-centroid retrieval achieves strong broad-class accuracy (Levels 1–3: `0.50–0.83` wF1) but collapses at Level 4 (`0.0925` / `0.0274`), confirming that **fine-grained 4th-digit substrate/catalytic specificity requires contrastive/task-specific fine-tuning and 3D active-site/structure awareness** (motivating Phases C–F).
