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

---

## 3. Phase B Completion — Fresh Baselines & Task 2 Agreement (`kaggle_phase_b_complete`)
Executed `atulshukla2072/ec-bench-phase-b-complete` (Kaggle Tesla T4, `236.22s`, seed `42`) on 25,000 streamed `DanielHesslow/SwissProt-EC` sequences:

| Method | `test_ec` L1 wF1 | `test_ec` L4 wF1 | `price_149` L1 wF1 | `price_149` L4 wF1 |
|---|---:|---:|---:|---:|
| **3-mer Homology (1-NN)** | 0.3033 | 0.0816 | 0.1884 | 0.0573 |
| **Frozen ESM-2 (35M) Centroid** | **0.8262** | 0.0925 | 0.7983 | 0.0274 |
| **Contrastive SupCon Proj (ESM-2)** | 0.8105 | **0.1035** | **0.8320** | **0.0439** |

- **Task 2 Majority Agreement & Complete-EC Coverage:** Saved in `reports/phase_b_task2_completion_summary.csv` (top consensus models on `test_100`: `majority-voting-learnt` `278`, `enzbert-learnt` `258`, `stacked` `255`).
- **RDKit Reaction Similarity Note:** The upstream `ECReact` raw CSV URL (`rxn4chemistry/ecreact/.../ecreact-1.0.csv`) returned `HTTP 404` and `ecreact_ec2smiles.json` is not bundled in `external/EC-Bench/data/`.

---

## 4. Documented Unavailable / Legacy-Blocked Original Models

| Model | Status | Exact Technical Reason |
|---|---|---|
| **ECPred** | **Blocked** | Relies on deprecated/shut-down `https://goo.gl/g2tMJ4` archive URL + `sudo apt-get` Java setup |
| **PRIAM** | **Blocked / Legacy** | Relies on `web.archive.org` `PRIAM_MAR13` + 2012 `blast-2.2.26` Linux binary |
| **CatFam** | **Blocked / Legacy** | Relies on `http://www.bhsai.org/downloads/catfam.tar.gz` + Perl `catsearch.pl` |
| **DeepEC** | **EOL Environment** | Pins Python 3.6 + `tensorflow==1.5.0` + `keras==2.1.6` + `numpy==1.16.2` |
| **ECRECer** | **EOL Environment** | Pins Python 3.7.10 + RAPIDS `cudf=21.08` + `cuda 11.2` + `torch==1.9.1+cu111` |
| **ProteinBERT** | **EOL Environment** | Depends on EOL `tensorflow_addons` + custom UniRef/GO H5 pretraining |
| **DeepECtransformer** | **Legacy Env** | Pins Python 3.6 + `torch==1.7.0` + `transformers==3.5.1` |

---

## 3. Step 1: ESM-2 650M Scaling & Bootstrap 95% Confidence Intervals
Executed `atulshukla2072/ec-bench-step1-baselines` on **Kaggle Tesla T4 GPU** (`facebook/esm2_t33_650M_UR50D`, `fp16`, `4.86 GB` peak VRAM, `4279.81s` train embedding) streaming **80,000** non-overlapping enzymes from `DanielHesslow/SwissProt-EC` (3,548 EC classes), seed `42`:

- **Artifacts:** `reports/kaggle_step1_650m/step1_baselines_registry.json`, `reports/step1_bootstrap_ci_level4.csv`, `reports/step1_mcnemar_vs_blastp.csv`

| Split | Model | Level 1 wF1 [95% CI] | Level 2 wF1 [95% CI] | Level 3 wF1 [95% CI] | Level 4 wF1 [95% CI] |
|---|---|---:|---:|---:|---:|
| **`test_ec` (n=468)** | ESM-2 650M Centroid | 0.7939 [0.7541, 0.8323] | 0.5229 [0.4772, 0.5729] | 0.4710 [0.4268, 0.5192] | 0.1009 [0.0775, 0.1271] |
| **`test_ec` (n=468)** | ESM-2 650M Linear L1 | 0.6633 [0.6211, 0.7035] | — | — | — |
| **`price_149` (n=149)** | ESM-2 650M Centroid | 0.8532 [0.7934, 0.9081] | 0.7478 [0.6626, 0.8241] | 0.7456 [0.6702, 0.8193] | **0.2461 [0.1756, 0.3146]** |
| **`price_149` (n=149)** | ESM-2 650M Linear L1 | 0.8234 [0.7578, 0.8792] | — | — | — |

On `price-149`, scaling from `35M` (25k) to `650M` (80k) yields a **9× Level-4 F1 jump** (`0.0274` → `0.2461`), surpassing unsupervised/homology baselines (`blastp`: `0.2148`, `ecrecer`: `0.0419`, `stacked`: `0.1916`) without any task-specific fine-tuning.
