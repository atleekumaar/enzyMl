# Part 3 Novelty Upgrade: Catalytic-Window Fusion & Low-Homology Sequence-Identity Splits

**Kaggle Kernel:** `atulshukla2072/aithyra-catalytic-kinetics-and-identity-splits` (T4 GPU)  
**Script:** [`kaggle/ec_bench_part3_novelty/train_catalytic_kinetics_and_splits.py`](../kaggle/ec_bench_part3_novelty/train_catalytic_kinetics_and_splits.py)  
**Raw Registry:** [`reports/kaggle_part3_novelty/part3_catalytic_splits_registry.json`](kaggle_part3_novelty/part3_catalytic_splits_registry.json)  
**Execution Log:** [`reports/kaggle_part3_novelty/aithyra-catalytic-kinetics-and-identity-splits.log`](kaggle_part3_novelty/aithyra-catalytic-kinetics-and-identity-splits.log)

## 1. Dataset & Motif Coverage

- **Dataset:** `petadex/petai-labels-kinetics` (`source_table`, streamed from Hugging Face Hub)
- **Size:** `434` experimental $\log_{10}(k_{\text{cat}}/K_m)$ rows, `208` enzyme names, `186` unique sequences
- **Catalytic `GxSxG` Motif Coverage:** `165 / 186` unique sequences (`88.7%`) contain a canonical `GxSxG` nucleophilic serine motif (`±8 aa` ESM-2 650M window pooled)
- **Runtime / Seed:** `45.97 s` / `42`

## 2. Feature Ablation (5-Fold Enzyme-GroupKFold, 208 Clusters)

| Feature Set | Ridge $\rho$ (95% CI) | Cross-Modal MLP $\rho$ (95% CI) |
|---|---:|---:|
| Global ESM-2 650M + Morgan FP | `0.4571 [0.3637, 0.5413]` | `0.5713 [0.4891, 0.6423]` |
| **+ Catalytic Window (`GxSxG ±8aa`) + RDKit PhysChem** | **`0.4856 [0.4030, 0.5642]`** | **`0.5772 [0.4960, 0.6451]`** |

## 3. Low-Homology Sequence-Identity Cluster Holdouts (Catalytic-Rich Features)

| Holdout Split | Clusters | Ridge $\rho$ (95% CI) | Catalytic MLP $\rho$ (95% CI) |
|---|---:|---:|---:|
| Enzyme-GroupKFold | `208` | `0.4856 [0.4030, 0.5642]` | **`0.5772 [0.4960, 0.6451]`** |
| **70% Identity Holdout** | `106` | `0.4263 [0.3383, 0.5062]` | `0.4043 [0.3150, 0.4860]` |
| **50% Identity Holdout** | `100` | `0.2494 [0.1524, 0.3359]` | `0.2530 [0.1656, 0.3409]` |
| **30% Identity Holdout** | `88` | `0.2944 [0.2013, 0.3857]` | **`0.3757 [0.2884, 0.4596]`** |

## 4. Scientific Takeaway

- Grouping only by `Enzyme` name (`208` clusters) overestimates generalization (`0.5772`) compared with strict **30%–70% sequence-identity cluster holdouts (`0.2530–0.4043`)**, demonstrating measurable homology leakage across closely related esterases/cutinases.
- Even at the strictest **30% identity holdout (`88` clusters)**, the **Catalytic-Aware Cross-Modal MLP** outperforms Ridge (`0.3757` vs. `0.2944`, `+0.0813` $\Delta\rho$).
