# Part 2 Upgrade: Trainable Cross-Modal Kinetics MLP (`petadex/petai-labels-kinetics`)

**Kaggle Kernel:** `atulshukla2072/aithyra-trainable-kinetics-mlp` (T4 GPU, `enable_internet: true`)  
**Script:** [`kaggle/ec_bench_part2_upgrade/train_substrate_dock_kaggle.py`](../kaggle/ec_bench_part2_upgrade/train_substrate_dock_kaggle.py)  
**Raw Registry:** [`reports/kaggle_part2_upgrade/part2_trainable_kinetics_registry.json`](kaggle_part2_upgrade/part2_trainable_kinetics_registry.json)  
**Execution Log:** [`reports/kaggle_part2_upgrade/aithyra-trainable-kinetics-mlp.log`](kaggle_part2_upgrade/aithyra-trainable-kinetics-mlp.log)

## 1. Experiment Configuration

- **Dataset:** `petadex/petai-labels-kinetics` (`source_table`, streamed from Hugging Face Hub)
- **Sample Size:** `434` experimental $\log_{10}(k_{\text{cat}}/K_m)$ rows across `208` distinct enzymes
- **Cross-Validation:** 5-fold `GroupKFold` grouped by enzyme (`Enzyme`) to prevent same-enzyme leakage across folds
- **Features:** `ESM-2 650M` (`facebook/esm2_t33_650M_UR50D`) sequence embeddings + `RDKit` Morgan fingerprints
- **Random Seed:** `42`
- **Runtime:** `40.08 s`

## 2. Verified Results (5-Fold Enzyme-GroupKFold)

| Model | Features | Spearman $\rho$ | 95% Bootstrap CI |
|---|---|---:|---:|
| Ridge Baseline | ESM-2 650M + Morgan FP | `0.4148` | `[0.3184, 0.5030]` |
| **Cross-Modal MLP (PyTorch)** | **ESM-2 650M + Morgan FP** | **`0.5776`** | **`[0.4975, 0.6467]`** |

## 3. Interpretation

- Replacing linear Ridge regression with a trainable **Cross-Modal MLP** over concatenated `ESM-2 650M` + `RDKit Morgan` representations improved enzyme-grouped out-of-fold Spearman correlation from **`0.4148`** to **`0.5776`** (+`0.1628` $\Delta\rho$), with non-overlapping/shifted 95% confidence bounds (`[0.3184, 0.5030]` vs. `[0.4975, 0.6467]`).
- Because grouping by `Enzyme` prevents memorizing enzyme baselines across splits, this gain reflects improved non-linear enzyme–substrate interaction modeling.
- Computational predictions remain a surrogate ranking signal, not an experimental $k_{\text{cat}}/K_m$ measurement.
