# EC-Bench Model Catalog

EC-Bench evaluates **10 representative prediction methods** (spanning 14 model variants in `results_*.csv` when separating regular vs. learnt thresholding and CLEAN Triplet vs. SupCon) plus **3 ensemble baselines** (`majority-voting-regular`, `majority-voting-learnt`, `stacked`).

| # | Model | Paradigm | Directory / Entrypoint | Environment & Key Dependencies | Checkpoints / External Downloads | Reproducibility Risk |
|---|---|---|---|---|---|---|
| 1 | **BLASTp (DIAMOND)** | Homology (Sequence KNN) | `tfpc/blastp.py` (`SequenceKNN`, `tool="DIAMOND"`) | `diamond v2.1.8` + `tfpc` Python env | Built from `train_blastp.json` (no external checkpoint) | **Low** — easily reproducible on CPU |
| 2 | **CatFam** | Profile HMM / Sequence family | `CatFam/run_model.sh` (`source/catsearch.pl`) | Perl + CatFam DB | `http://www.bhsai.org/downloads/catfam.tar.gz` (`CatFam4D99R`) | **High** — legacy HTTP download & Perl scripts; Linux-oriented |
| 3 | **PRIAM** | Position-specific scoring matrices (PSSM) | `priam/run_model.sh` (`PRIAM_search.jar`) | Java JRE + legacy `blast-2.2.26` | `web.archive.org/.../PRIAM_MAR13/Distribution.zip` + NCBI FTP `blast-2.2.26` | **High** — relies on Wayback Machine archive & 2012 BLAST binary |
| 4 | **DeepEC** | Deep Learning (3 CNNs + homology) | `DeepEC/run_model.sh` (`deepec.py`) | Python 3.6, `tensorflow==1.5.0`, `keras==2.1.6`, `diamond=0.9.24`, `numpy==1.16.2` | Bundled/downloaded DeepEC weights | **High** — TF 1.5 / Python 3.6 deprecated & incompatible with modern CUDA/GPUs |
| 5 | **ECPred** | Ensemble of BLAST, SPMap, Pepstats + SVM | `ECPred/run_model.sh` (`ECPred.jar`) | Java JRE/JDK + `build-essential` (`sudo apt-get`) | `https://goo.gl/g2tMJ4` (`ECPred.tar.gz`) | **Critical** — `goo.gl` URLs are deprecated/shut down; Linux `apt-get` |
| 6 | **ECRECer** | Multi-task DL + ESM/UniRep + homology | `ECRECer/` (`benchmark_train.py`, `benchmark_test.py`) | Python 3.7.10, `cudf=21.08`, `cuda=11.2`, `torch==1.9.1`, `tf==2.6.1`, `fair-esm==0.4.0`, `jax==0.2.22` | `diamond` binary bundled in `ECRECer/`; requires ESM/UniRep weights | **High** — heavy legacy RAPIDS/CUDA 11.2 env |
| 7 | **DeepECtransformer** | Transformer + ESM-1b + homology | `deepectransformer/run_deepectransformer.py` | Python 3.6, `torch==1.7.0`, `transformers==3.5.1`, `diamond==2.0.11` | Pretrained DeepECtransformer weights | **Medium-High** — legacy Python 3.6 / PyTorch 1.7; runs on CPU (`-g cpu`) |
| 8 | **CLEAN** | Contrastive Learning (Triplet & SupCon) on ESM-1b | `CLEAN/run_model.sh` (`Dockerfile`, `app/build.py`) | Python 3.10.4, `pytorch==1.11.0`, `cuda 11.3`, `facebookresearch/esm` | ESM-1b (`esm1b_t33_650M_UR50S`) + trained CLEAN weights | **Low-Medium** — modern Python 3.10; cleanly runnable on Kaggle GPU |
| 9 | **EnzBERT (TFPC)** | Fine-tuned Transformer pLM (ProtBERT/UniParc+BFD) | `tfpc/training.py`, `tfpc/predictions.py` | Python 3.7, `tfpc/requirements.txt`, `diamond v2.1.8` | `https://zenodo.org/records/7253910/files/data.zip` | **Medium** — Zenodo download available; requires GPU for fine-tuning |
| 10 | **ProteinBERT** | Pretrained + fine-tuned pLM (GO-aware) | `proteinBERT/multiclass_classifiction.py` | `tensorflow`, `tensorflow_addons`, `h5py`, `pyfaidx` | UniRef/GO pretraining (`pretrain_go_frequent_8943.csv`) | **Medium-High** — `tensorflow_addons` is EOL; requires custom pretraining/H5 |

### Ensemble Baselines (Computed in `code/results.ipynb`)
- **Majority Voting (`majority-voting-regular`, `majority-voting-learnt`):** Per-level weighted/unweighted voting across model predictions.
- **Stacking (`stacked`):** Meta-classifier trained on `ensemble_ec.csv` (`ens-{30,100}`) predictions.
