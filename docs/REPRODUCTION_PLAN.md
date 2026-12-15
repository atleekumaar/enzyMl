# Phase B Reproduction Plan

## Objectives
Reproduce EC-Bench's exact evaluation protocol and baseline results in a clean, modular Python implementation (`src/`) without modifying `external/EC-Bench`.

---

## Stage B1: Exact Metric & Evaluation Protocol Verification (CPU, Local)
1. **Verify Reported Numbers from Bundled Predictions:**
   - Parse `external/EC-Bench/data/results_test_{100,30}_go_3.csv` and `results_price_149_{100,30}_go_3.csv`.
   - Re-implement the exact `f1(df, col, level, avg='weighted')` (and `'macro'`), `precision`, `recall`, `coverage`, and `majority agreement` functions from `code/results.ipynb`.
   - Reconstruct `ecreact_ec2smiles.json` from ECReact (lightweight CSV) and verify RDKit `CreateStructuralFingerprintForReaction` Tanimoto similarity for Tasks 2 & 3.
   - Output a verified **Reported vs. Re-computed Baseline Table** across all 14 model variants + 3 ensembles for `test_ec` (468) and `price-149` (149) at 100% and 30% thresholds.

## Stage B2: Clean Dataset & Split Reproduction
1. **Fix Upstream Preprocessing Bugs in `src/` (Documented):**
   - Port `code/create_train_test_data.py` with fixes for `--threshold` typo, `clusterRes_cluster.tsv` filename, `seq` column name, and `f'cluster-{t}/ids_to_remove.txt'`.
2. **Acquire Training Splits (100% & 30%):**
   - Use the official EC-Bench Dropbox pre-built training splits (referenced in `data/readme.md`) or stream/filter UniProt Swiss-Prot 2018-02, verifying exact row counts and zero sequence/ID overlap with `test_ec.csv` and `price-149.csv`.
   - Store dataset checksums, row counts, and split manifests.

## Stage B3: Runnable Baseline Execution (CPU & Kaggle GPU)
Run available baselines from scratch on the reproduced `100%` and `30%` splits, logging config, seed, hardware, runtime, peak RAM/VRAM, and git commit:
- **CPU-runnable:**
  1. **BLASTp / DIAMOND (`SequenceKNN`)** — fast, deterministic homology baseline.
  2. **DeepECtransformer** (if legacy env or modernized PyTorch wrapper is compatible) — CPU/GPU inference.
- **Kaggle GPU-runnable (with user permission before job):**
  3. **CLEAN (Triplet & SupCon)** — modern Python 3.10 + ESM-1b (`esm1b_t33_650M_UR50S`, ~2.5 GB checkpoint).
  4. **EnzBERT (TFPC)** — fine-tuned ProtBERT/UniParc+BFD if Zenodo weights/data are accessible.
- **Documented Unavailable / Legacy-Blocked Models:**
  - Explicitly record any models blocked by dead URLs (`ECPred` `goo.gl/g2tMJ4`), EOL frameworks (`DeepEC` TF 1.5 / Python 3.6, `ProteinBERT` `tensorflow_addons`), or legacy Perl/archive binaries (`CatFam`, `PRIAM` Wayback Machine) unless containerized cleanly.

## Stage B4: Reproducibility Report
- Produce `reports/REPRODUCIBILITY_REPORT.md` comparing **Paper Reported** vs. **Bundled-CSV Re-verified** vs. **Freshly Executed** metrics, with full experiment metadata.
