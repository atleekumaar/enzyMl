# SOTA Kinetics Comparison (SaProt 650M + 3D Contacts) & 30-Assay ProteinGym Report

## 1. Multi-Baseline Kinetics Benchmark (`petadex/petai-labels-kinetics`)

**Kaggle Kernel:** `atulshukla2072/aithyra-3d-contacts-saprot` (T4 GPU, `91.67 s`, seed `42`)  
**Raw Registry:** [`reports/kaggle_3d_saprot/contacts_3d_saprot_registry.json`](kaggle_3d_saprot/contacts_3d_saprot_registry.json)  
**Dataset & Coverage:** `434` experimental $\log_{10}(k_{\text{cat}}/K_m)$ rows across `186` unique enzyme sequences (`186 / 186` = **`100%`** 3D contact maps extracted via `ESM-2 650M` `predict_contacts` + `GxSxG` catalytic neighborhood, plus off-the-shelf **`westlake-repl/SaProt_650M_AF2`**).

| Holdout Split (Clusters) | Ridge | `UniKP`-Tree (`ET+HGB`) | `DLKcat`-Attn | `ESM-2 + 3D Contacts` | `SaProt-650M` MLP | **Fused `3D + SaProt + ESM-2` MLP** |
|---|---:|---:|---:|---:|---:|---:|
| **Enzyme-Group (`208`)** | `0.4582` | `0.5976` | `0.5935` | `0.5898` | `0.6163` | **`0.6211 [0.5468, 0.6843]`** |
| **70% Identity (`108`)** | `0.2507` | `0.4661` | `0.4880` | `0.4239` | **`0.4907`** | `0.4883` |
| **30% Identity (`89`)** | `0.2543` | `0.2652` | `0.2336` | `0.2729` | **`0.2734`** | `0.2725` |

- **Key Takeaway:** Fusing **186/186 3D contact-map geometry** with off-the-shelf **`westlake-repl/SaProt_650M_AF2`** achieves **`0.6211`** on Enzyme-GroupKFold, while `SaProt-650M` and `ESM-2 + 3D Contacts` outperform `Ridge`, `UniKP`-Tree, and `DLKcat`-Attn on strict `30%` low-homology holdouts (`0.2729–0.2734` vs `0.2336–0.2652`).

---

## 2. Large-Scale 30-Assay ProteinGym DMS Benchmark (`3,600` Variants)

**Kaggle Kernel:** `atulshukla2072/aithyra-proteingym-30assay` (T4 GPU, `326.93 s`, seed `42`)  
**Raw Registry:** [`reports/kaggle_proteingym_30/proteingym_30assay_registry.json`](kaggle_proteingym_30/proteingym_30assay_registry.json)  
**Source:** `genbio-ai/ProteinGYM-DMS` (streamed from Hugging Face Hub)

- **Assays Evaluated:** `30` (`120` variants per assay = **`3,600` variants**)
- **Model:** `facebook/esm2_t33_650M_UR50D` (Masked LM log-likelihood)
- **Mean Spearman $\rho$:** **`0.2363`** (Median: `0.1163`)
- **Mean Precision@10:** **`0.4633`** (reaching `0.70–0.80` on `len771` assays)
