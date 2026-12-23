# SOTA Kinetics Comparison & 30-Assay ProteinGym Scale-Up Report

## 1. Multi-Baseline Kinetics Benchmark (`petadex/petai-labels-kinetics`)

**Kaggle Kernel:** `atulshukla2072/aithyra-true3d-and-baselines` (T4 GPU, `1243.25 s`, seed `42`)  
**Raw Registry:** [`reports/kaggle_3d_baselines/true_3d_and_baselines_registry.json`](kaggle_3d_baselines/true_3d_and_baselines_registry.json)  
**Dataset:** `434` experimental $\log_{10}(k_{\text{cat}}/K_m)$ rows across `186` unique enzyme sequences (`208` enzyme groups).

| Holdout Split (Clusters) | Ridge | `UniKP`-Tree (`ET+HGB`) | `DLKcat`-CrossAttn | `CrossModalMLP` (`Seq+Sub`) | **Catalytic-Window MLP (`GxSxG+Seq+Sub`)** |
|---|---:|---:|---:|---:|---:|
| **Enzyme-Group (`208`)** | `0.4578` | `0.5822` | **`0.5925`** | `0.5805` | `0.5764` |
| **70% Identity (`107`)** | `0.3238` | `0.4989` | `0.4925` | `0.4569` | **`0.4991`** |
| **30% Identity (`89`)** | `0.2547` | `0.2439` | `0.2375` | `0.2506` | **`0.2898`** |

> [!NOTE]
> `facebook/esmfold_v1` checkpoint loading/folding exceeded the `1200 s` folding budget guard (`n_esmfold_3d_folded: 0`), so the `cross_modal_mlp_3d_true` branch operated on `ESM-2 650M` global + `GxSxG ±8aa` catalytic-window + `RDKit Morgan/PhysChem` features with zero-padded 3D slots. Notice that under the strictest **30% sequence-identity holdout (`89` clusters)**, the **Catalytic-Window MLP (`0.2898 [0.1933, 0.3747]`)** outperforms all baselines including `UniKP`-Tree (`0.2439`) and `DLKcat`-CrossAttn (`0.2375`).

---

## 2. Large-Scale 30-Assay ProteinGym DMS Benchmark (`3,600` Variants)

**Kaggle Kernel:** `atulshukla2072/aithyra-proteingym-30assay` (T4 GPU, `326.93 s`, seed `42`)  
**Raw Registry:** [`reports/kaggle_proteingym_30/proteingym_30assay_registry.json`](kaggle_proteingym_30/proteingym_30assay_registry.json)  
**Source:** `genbio-ai/ProteinGYM-DMS` (streamed from Hugging Face Hub)

- **Assays Evaluated:** `30` (`120` variants per assay = **`3,600` variants**)
- **Model:** `facebook/esm2_t33_650M_UR50D` (Masked LM log-likelihood)
- **Mean Spearman $\rho$:** **`0.2363`** (Median: `0.1163`)
- **Mean Precision@10:** **`0.4633`** (reaching `0.70–0.80` on `len771` assays)
