# EC-Bench Dataset Catalog

## 1. Bundled Datasets in `external/EC-Bench/data/`

| File | Rows | Columns | Purpose |
|---|---|---|---|
| `test_ec.csv` / `test_ec.fasta` | **468** | `id, seq, ec_number` | Swiss-Prot 2023-01 test set (filtered against 2018-02 & requiring AlphaFold 3D coordinates) |
| `price-149.csv` / `price-149.fasta` | **149** | `id, ec_number, seq` | Manually curated challenging benchmark from CLEAN (Price et al. / Yu et al., 2023) |
| `price.csv` | **184** | `id, ec_number, seq` | Unfiltered Price dataset |
| `results_test_100_go_3.csv` | **468** | 19 cols (14 model variants + 3 ensembles + `ec_number`, `species`) | Pre-computed benchmark predictions on `test_ec` (100% similarity split) |
| `results_test_30_go_3.csv` | **468** | 19 cols | Pre-computed benchmark predictions on `test_ec` (30% similarity split) |
| `results_price_149_100_go_3.csv` | **149** | 19 cols (includes `clean-triplet`, no `species`) | Pre-computed benchmark predictions on `price-149` (100% similarity split) |
| `results_price_149_30_go_3.csv` | **149** | 19 cols | Pre-computed benchmark predictions on `price-149` (30% similarity split) |

---

## 2. External Data Sources & Preprocessing Protocol

| Dataset Split | Source & Version | Download / Access | Preprocessing & Filtering |
|---|---|---|---|
| **Pretraining** | UniProtKB TrEMBL `2018-02` + GOA (`goa_uniprot_all.gaf.gz`) | `ftp.uniprot.org` (`knowledgebase2018_02.tar.gz`) & `ftp.ebi.ac.uk` | Deduplicated `(id, seq)`; Price-149 IDs removed; top **8,943** frequent GO terms (`>=100` occurrences) via `code/go_creator.py` |
| **Training (100% & 30%)** | UniProtKB Swiss-Prot `2018-02` | `knowledgebase2018_02.tar.gz` or pre-built Dropbox link in `data/readme.md` | Non-enzymes (`ec_number == '-'`) removed; Price-149 IDs removed; filtered to sequences with AlphaFold Swiss-Prot v4 PDBs (`train_having_3d.fasta`); MMseqs2-filtered against `test + price-149` at `t=100%` or `t=30%` |
| **Ensemble (`ens-100`, `ens-30`)** | UniProtKB Swiss-Prot `2023-02` | `uniprot_sprot-only2023_02.tar.gz` | Non-enzymes removed; sequences/IDs overlapping `train`, `test`, `price` removed; MMseqs2-filtered at threshold `t` |
| **Test** | UniProtKB Swiss-Prot `2023-01` | `uniprot_sprot-only2023_01.tar.gz` (and bundled `data/test_ec.csv`) | Non-enzymes removed; sequences/IDs overlapping `train`/`pretrain` removed; filtered to sequences with AlphaFold v4 PDBs |
| **3D Coordinates** | AlphaFold DB Swiss-Prot v4 | `ftp.ebi.ac.uk/.../swissprot_pdb_v4.tar` | `N, CA, C, O` backbone coordinates extracted into `swissprot_coordinates.json` |
| **Reaction SMILES** | ECReact (`github.com/rxn4chemistry/ecreact`) | External GitHub / `ECReact.csv` | Mapped to `ecreact_ec2smiles.json` for RDKit reaction Tanimoto similarity |

### MMseqs2 Clustering Parameters (`run_mmseqs2.sh`)
1. `100%`: `mmseqs easy-cluster all.fasta clusterRes cluster-100/ --min-seq-id 1.0 -c 1.0 --cov-mode 1`
2. Length filter: `seqkit seq -m 11` (minimum length 11 aa)
3. `90%`, `70%`, `50%`, `30%`: sequential `mmseqs easy-cluster` with `--min-seq-id {0.9,0.7,0.5,0.3} -c 0.8 --cov-mode 1`.

---

## 3. Data Quality & Provenance Observations
- **Temporal Split:** Training (`2018-02`) vs. Test (`2023-01`) is a strong temporal holdout, but `results_test_*.csv` contains only **468** test proteins because of the strict requirement that both train and test sequences have AlphaFold v4 Swiss-Prot PDBs (`train_having_3d.fasta`, `test_having_3d.fasta`)—even though none of the 10 evaluated sequence-only models actually consume 3D coordinates.
- **No Confirmed Non-Enzyme Negative Set:** `data_preprocessing.py` drops all rows with `ec_number == '-'` (`train = train[train.ec_number != '-']`). Consequently, EC-Bench evaluates *which EC* an enzyme has, not *whether* a protein is an enzyme.
- **Streaming / Cloud Strategy for Phase B+:** Full TrEMBL/AlphaFold tarballs are multi-tens of GB. For Phase B+, we will use the pre-filtered splits (or Hugging Face / UniProt REST streaming for targeted subsets) and run heavy GPU jobs on Kaggle GPU.
