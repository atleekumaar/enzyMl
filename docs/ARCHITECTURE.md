# EC-Bench Architecture

## 1. End-to-End Pipeline Overview

EC-Bench is structured as a multi-stage offline pipeline orchestrated by shell scripts and evaluated in a Jupyter notebook (`code/results.ipynb`), rather than a unified Python package.

```
[1. Data Acquisition]
  download_data.sh -> code/download_data.py
    ├── UniProt Swiss-Prot (2018-02 train, 2023-01 test, 2023-02 ensemble)
    ├── UniProt TrEMBL (2018-02 pretrain)
    ├── AlphaFold Swiss-Prot v4 PDBs (swissprot_pdb_v4.tar)
    └── GOA UniProt annotations (goa_uniprot_all.gaf.gz)
          │
          ▼
[2. Preprocessing & Filtering]
  extract_coordinates.sh -> code/extract_coordinates.py (N, CA, C, O -> swissprot_coordinates.json)
  data_preprocessing.sh  -> code/data_preprocessing.py (ECRECer exactec + minitools)
    ├── Deduplicate (id, seq), format EC, filter non-enzymes ('-')
    ├── Remove test seqs/IDs overlapping train/pretrain; remove Price-149 from train/pretrain
    └── Filter train/test to sequences with 3D coordinates (train_having_3d.fasta, test_having_3d.fasta)
          │
          ▼
[3. Sequence-Identity Clustering & Split Creation]
  run_mmseqs2.sh -> mmseqs easy-cluster at 100%, 90%, 70%, 50%, 30% (cov-mode 1, -c 0.8)
  create_data.sh -> code/create_train_test_data.py
    └── Removes train/ensemble sequences clustering with test/Price-149 at threshold t -> cluster-{t}/{train_ec,test_ec,ensemble_ec}.csv
  go_creator.sh  -> code/go_creator.py (Top 8,943 frequent GO terms for pretraining)
          │
          ▼
[4. Independent Model Training & Inference]
  Each model runs in its own isolated conda/virtualenv/Java/Perl/Docker environment:
    ├── Homology / Profile: BLASTp (DIAMOND via tfpc/blastp.py), CatFam, PRIAM
    ├── Legacy DL / Hybrid: DeepEC, ECPred, ECRECer
    ├── Transformer / Contrastive: DeepECtransformer, CLEAN (Triplet & SupCon)
    └── Pretrained pLMs: EnzBERT (tfpc), ProteinBERT
          │
          ▼
[5. Post-Processing, Ensembling & Evaluation (code/results.ipynb)]
  ├── Thresholding: Regular (max > 0.8 -> > 0.5 else argmax) vs. Learnt (per-class F1 grid search)
  ├── Ensembles: Majority Voting (regular & learnt) and Stacking meta-classifier
  └── 3 Evaluation Tasks + Resource Profiling:
        ├── Task 1: Exact EC Prediction (Weighted/Macro Precision, Recall, F1 across EC levels 1–4)
        ├── Task 2: EC Number Completion (Coverage, Majority Agreement Rate, Reaction Similarity)
        └── Task 3: Partial / Additional EC Recommendation (Coverage, Reaction Similarity via RDKit + ECReact)
```

---

## 2. Three Evaluation Tasks

1. **Task 1 — Exact EC Number Prediction:**
   - Multi-label classification at EC hierarchy levels 1, 2, 3, and 4 (`test_ec.csv` [468], `price-149.csv` [149]).
   - Computed via `sklearn.preprocessing.MultiLabelBinarizer` and `precision_score`, `recall_score`, `f1_score` with `average='weighted'` (and `'macro'`).
2. **Task 2 — EC Number Completion:**
   - Evaluates how models complete partial EC numbers (e.g., `1.2.-.-` -> `1.2.99.10`) where ground truth may be incomplete.
   - Measured by **Coverage** (% of proteins receiving a complete 4-level EC prediction), **Agreement Rate** (count/fraction of proteins where a model agrees with the >50% majority consensus across models), and **Reaction Similarity** (RDKit `CreateStructuralFingerprintForReaction` Tanimoto similarity against ECReact SMILES).
3. **Task 3 — Partial / Additional EC Number Recommendation:**
   - Evaluates novel/unseen or additional multi-functional EC predictions beyond the primary ground-truth label.
   - Measured by **Coverage**, **Average Reaction Similarity**, and **Weighted Reaction Similarity** (`mean_similarity * coverage / 100`).

---

## 3. All Original Evaluation Metrics

| Category | Metric | Exact Definition in `results.ipynb` |
|---|---|---|
| Classification | **Weighted F1, Precision, Recall** | `sklearn.metrics.{f1,precision,recall}_score(..., average='weighted')` per EC level 1–4 |
| Completion | **Coverage (%)** | `count(pred > 0 or non-'-') * 100 / N` |
| Completion | **Agreement Rate** | Count of samples where model prediction matches strict majority (`count > len(all_preds)/2`) |
| Reaction | **Reaction Similarity** | Mean pairwise Tanimoto similarity of RDKit reaction structural fingerprints (`rdChemReactions.CreateStructuralFingerprintForReaction`) using ECReact SMILES |
| Reaction | **Weighted Similarity Avg** | `mean(similarity[similarity > 0]) * coverage / 100` |
| Resources | **Memory (GiB), Model Size (MiB), Runtime (s)** | Reported in paper/benchmark for training & inference footprint |
