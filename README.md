# EC-Bench Reproduction & Uncertainty-Aware Enzyme Discovery

A reproducible research codebase auditing and reproducing [EC-Bench](https://github.com/dsaeedeh/EC-Bench) (Davoudi et al., *Bioinformatics Advances*, 2026; MIT License), extended with calibrated enzyme/non-enzyme gating, selective abstention, AlphaFold 3D structure feature fusion, and PET-hydrolase bioremediation screening.

## Repository Structure
- `docs/` — Phase A repository audit, architecture, model & dataset catalogs, reproduction plan, research gap analysis, Phase D–E proposals, modular architecture, and paper outline
- `src/` — Modular, unit-tested Python package (`ecbench`, `gating`, `uncertainty`, `structure_features`, `fusion`, `bioremediation`)
- `scripts/` — CPU verification scripts (`verify_bundled_baselines.py`)
- `tests/` — Unit tests (`test_metrics.py`, `test_extensions.py`)
- `kaggle/` — Self-contained Kaggle GPU + Hugging Face streaming experiment kernels
- `reports/` — Re-verified EC-Bench baseline tables, Kaggle GPU experiment registries, and reproducibility/extension reports

## Attribution & License
- Upstream benchmark reference: `dsaeedeh/EC-Bench` (MIT License, Copyright 2025 Saeedeh Davoudi).
- All reproduced metrics and extensions are explicitly documented and separated from upstream reference code.
