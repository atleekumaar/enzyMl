# Large-Scale HF Streaming Benchmark Report (`ProteinGym DMS` + `petadex` Kinetics)

**Kaggle Kernel:** `atulshukla2072/aithyra-scale-dms-petase` (v3)  
**Hardware:** Kaggle Tesla T4 GPU, `seed = 42`, runtime `86.90s`  
**Zero Local Datasets:** All data streamed directly from Hugging Face Hub inside Kaggle GPU.  
**Raw Registry:** `reports/kaggle_scale_dms_v3/scale_dms_registry.json`

---

## 1. `petadex/petai-labels-kinetics` — Substrate-Conditioned Kinetics (`n = 434`, `208` Enzymes, `31` Substrates)
Evaluated under **5-fold Enzyme-GroupKFold** (strictly unseen enzymes in validation) predicting $\log_{10}(k_{\text{cat}}/K_m)$:

| Feature Set | Spearman $\rho$ | 95% Bootstrap CI (1,000 resamples) |
|---|---:|---:|
| `sequence_only` (`ESM-2 650M`) | 0.3209 | `[0.2360, 0.4031]` |
| `substrate_only` (`SMILES TF-IDF`) | 0.3100 | `[0.2169, 0.4000]` |
| **`seq_plus_substrate` (Fused)** | **0.3677** | **`[0.2747, 0.4592]`** |

**Key Finding:** Fusing `ESM-2 650M` protein embeddings with substrate SMILES improves kinetic efficiency ranking across `208` unseen polyesterase/PETase enzymes (`0.3209 -> 0.3677`).

---

## 2. `genbio-ai/ProteinGYM-DMS` — Streamed DMS Benchmark (`n = 900` Variants, `6` Assays)
Scored `900` DMS variants with `ESM-2 650M` (`fp16`) Masked Marginal PLL:

| Assay Bucket | `n` | Spearman $\rho$ | 95% Bootstrap CI | Precision@10 | Enrichment@10 |
|---|---:|---:|---:|---:|---:|
| `fold2_len771` | 150 | 0.4201 | `[0.2717, 0.5483]` | 0.50 | 1.0× |
| `fold3_len771` | 150 | **0.5025** | `[0.3775, 0.6238]` | **0.80** | **1.6×** |
| `fold4_len771` | 150 | 0.4205 | `[0.2666, 0.5442]` | 0.60 | 1.2× |
| `fold2_len287` | 150 | -0.1340 | `[-0.2662, 0.0081]` | **0.90** | **1.8×** |
| `fold3_len287` | 150 | -0.2200 | `[-0.3364, -0.0925]` | 0.40 | 0.8× |
| `fold4_len287` | 150 | -0.3339 | `[-0.4395, -0.2206]` | 0.30 | 0.6× |
