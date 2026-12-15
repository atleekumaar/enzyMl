# EC-Bench Repository Audit

**Primary Reference:**
- **Paper:** Davoudi, S., Henry, C. S., Miller, C. S., & Banaei-Kashani, F. (2026). *EC-Bench: a benchmark for enzyme commission number prediction.* Bioinformatics Advances, 6(1), vbag004. DOI: `10.1093/bioadv/vbag004`
- **Official Repository:** `https://github.com/dsaeedeh/EC-Bench`
- **Cloned Location:** `external/EC-Bench` (unmodified original reference)
- **Audited Commit Hash:** `5e98a2c632c6644f06975229ededbd09f4866809` (2026-02-08 02:09:22 -0500, `"Update image link to text link in README"`)
- **License:** MIT License (`Copyright (c) 2025 Saeedeh Davoudi`)

---

## 1. Repository Purpose & Scope
EC-Bench provides a standardized benchmarking framework for **Enzyme Commission (EC) number prediction** from protein sequences across 10 representative prediction methods (plus ensemble baselines), standardized UniProtKB/Price-149 datasets, sequence-identity-filtered splits, and 3 evaluation tasks.

---

## 2. Top-Level Directory & Script Inventory

| Path | Role | Notes / Findings |
|---|---|---|
| `README.md`, `LICENSE` | Documentation & MIT License | Attribution & citation details |
| `download_data.sh` | Downloads UniProt 2018-02, 2023-01, 2023-02, AlphaFold Swiss-Prot v4 PDBs, GOA | Calls `code/download_data.py 2023 01 2018 02 2023 02` |
| `extract_coordinates.sh` | Extracts N/CA/C/O backbone coordinates from AlphaFold PDBs | **Bug:** calls `extract_coordinates.py` instead of `code/extract_coordinates.py` |
| `data_preprocessing.sh` | Parses `.data.gz` via ECRECer tools, filters ECs & duplicates | Calls `code/data_preprocessing.py` |
| `run_mmseqs2.sh` | Clusters `all.fasta` at 100%, 90%, 70%, 50%, 30% sequence identity | Uses `mmseqs easy-cluster` + `seqkit seq -m 11` |
| `create_data.sh` | Generates `train_ec.csv`, `test_ec.csv`, `ensemble_ec.csv` per threshold | **Bug:** calls `code/create_data.py` instead of `code/create_train_test_data.py` |
| `go_creator.sh` | Maps GO terms from `goa_uniprot_all.gaf` to pretraining sequences | Calls `code/go_creator.py` |
| `prepare_task.sh` | Prepares ECRECer task dataset | Calls `ECRECer/tasks/prepare_task_dataset.py` |
| `code/` | Core data prep, stub `main.py`, and 128-cell `results.ipynb` | `main.py` is an incomplete stub; actual evaluation is in `results.ipynb` |
| `data/` | Pre-packaged test sets (`test_ec.csv`, `price-149.csv`, `price.csv`) & result CSVs | Includes `results_test_{100,30}_go_3.csv` and `results_price_149_{100,30}_go_3.csv`; `data/readme.md` links to Dropbox for train sets |
| `CatFam/`, `CLEAN/`, `DeepEC/`, `deepectransformer/`, `ECPred/`, `ECRECer/`, `priam/`, `proteinBERT/`, `tfpc/` | Model-specific wrappers, vendored code, and `run_model.sh` / job scripts | BLASTp is implemented inside `tfpc/blastp.py` via DIAMOND |

---

## 3. Critical Code & Reproducibility Issues Identified

1. **Broken Wrapper Scripts & Typos in `code/create_train_test_data.py`:**
   - `create_data.sh` invokes `code/create_data.py`, which does not exist (actual file: `code/create_train_test_data.py`).
   - `extract_coordinates.sh` invokes `extract_coordinates.py` from root instead of `code/extract_coordinates.py`.
   - `code/create_train_test_data.py` line 195 defines `--threshod` (typo), while line 199 reads `args.threshold` (`AttributeError`).
   - Line 114 uses non-f-string `'cluster-{t}/ids_to_remove.txt'`.
   - Line 198 expects `clusterEns_cluster.tsv`, whereas `run_mmseqs2.sh` produces `clusterRes_cluster.tsv`.
   - Lines 141, 147, 160 read `row["sequence"]`, whereas `data_preprocessing.py` writes column `seq`.
2. **Incomplete `code/main.py`:**
   - `code/main.py` is an unimplemented stub (`def main():` with empty body) referencing models not in the repo (`GLM4EC`, `UDSMProt`, `Penlight`, `ProteInfer`). All actual metric computation, thresholding, ensembling, and plotting live in the 128-cell `code/results.ipynb` notebook.
3. **Deprecated / Legacy Dependencies & External URLs:**
   - `DeepEC` requires Python 3.6 era `tensorflow==1.5.0`, `keras==2.1.6`, `numpy==1.16.2`.
   - `deepectransformer` pins `python_abi=3.6`, `torch==1.7.0`, `transformers==3.5.1`.
   - `ECRECer/env.yaml` pins `python=3.7.10`, `cudf=21.08.02`, `cuda 11.2`, `torch==1.9.1+cu111`, `tensorflow==2.6.1`, `jax==0.2.22`.
   - `ECPred` downloads from `https://goo.gl/g2tMJ4` (shortened URL, fragile/deprecated) and requires `sudo apt-get` for Java.
   - `CatFam` downloads from `http://www.bhsai.org/downloads/catfam.tar.gz` and runs Perl (`source/catsearch.pl`).
   - `PRIAM` downloads legacy `blast-2.2.26` and `PRIAM_MAR13` from `web.archive.org`.
4. **Hardcoded / Missing Intermediate Paths in `results.ipynb`:**
   - `results.ipynb` reads `ecreact_ec2smiles.json` (derived from `ECReact.csv` via `github.com/rxn4chemistry/ecreact`) which is not bundled in `data/`.
   - Threshold-learning (`huristics`, `GradientDescentThresholdOptimizer`) and ensemble (`majority-voting-*`, `stacked`) require `ens_ec.csv` and per-model probability outputs not bundled in `data/`.
5. **Compute & OS Constraints:**
   - All `.sh` scripts assume Linux (`bash`, `sbatch` Slurm, `wget`, `tar`, `awk`, `mmseqs2`, `diamond` Linux binaries).
   - Downloading full TrEMBL 2018-02 + AlphaFold Swiss-Prot v4 (`swissprot_pdb_v4.tar`) + `goa_uniprot_all.gaf.gz` requires tens to hundreds of GB of storage.

---

## 4. Attribution & Modification Policy
- `external/EC-Bench` is kept strictly unmodified as the upstream MIT-licensed reference.
- All reproduction fixes, modular extensions, and new experiments will be implemented in a separate source tree (`src/`), explicitly documenting every bug fix and protocol preservation.
