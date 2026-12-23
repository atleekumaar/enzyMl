# SOTA Kinetics Comparison & 30-Assay ProteinGym Scale-Up Report

## 1. SOTA Baselines vs. Cross-Modal MLP (`petadex/petai-labels-kinetics`)

**Kaggle Kernel:** `atulshukla2072/aithyra-sota-3d-kinetics` (T4 GPU, `611.34 s`, seed `42`)  
**Raw Registry:** [`reports/kaggle_sota_3d/sota_3d_kinetics_registry.json`](kaggle_sota_3d/sota_3d_kinetics_registry.json)  
**Dataset:** `434` experimental $\log_{10}(k_{\text{cat}}/K_m)$ rows across `186` unique enzyme sequences (`208` enzyme groups).

| Holdout Split (Clusters) | Ridge $\rho$ | UniKP-Style Tree Ensemble (`ET + HGB`) | **Cross-Modal MLP (`ESM-2 + Morgan + PhysChem`)** |
|---|---:|---:|---:|
| **Enzyme-Group (`208`)** | `0.4578` | `0.5822 [0.5051, 0.6473]` | **`0.5965 [0.5166, 0.6635]`** |
| **70% Identity (`108`)** | `0.4205` | `0.4901 [0.4022, 0.5648]` | **`0.5012 [0.4195, 0.5741]`** |
| **30% Identity (`89`)** | `0.2547` | `0.2439 [0.1473, 0.3330]` | **`0.2871 [0.1825, 0.3777]`** |

> [!NOTE]
> `facebook/esmfold_v1` checkpoint loading exceeded the `600 s` folding budget guard (`n_esmfold_3d_folded: 0`), so the `3d_catalytic` branch received zero structural features in this run (`0.5686` / `0.4213` / `0.2541`). True 3D structure folding across all `186` enzymes remains a dedicated multi-job / precomputed-PDB step.

---

## 2. Large-Scale 30-Assay ProteinGym DMS Benchmark (`3,600` Variants)

**Kaggle Kernel:** `atulshukla2072/aithyra-proteingym-30assay` (T4 GPU, `326.93 s`, seed `42`)  
**Raw Registry:** [`reports/kaggle_proteingym_30/proteingym_30assay_registry.json`](kaggle_proteingym_30/proteingym_30assay_registry.json)  
**Source:** `genbio-ai/ProteinGYM-DMS` (streamed from Hugging Face Hub)

- **Assays Evaluated:** `30` (`120` variants per assay = **`3,600` variants**)
- **Model:** `facebook/esm2_t33_650M_UR50D` (Masked LM log-likelihood)
- **Mean Spearman $\rho$:** **`0.2363`** (Median: `0.1163`)
- **Mean Precision@10:** **`0.4633`** (reaching `0.70–0.80` on `len771` assays)
