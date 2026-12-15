# Phase F: Modular System Architecture

Every module in `src/` is independently testable and strictly separated from the unmodified `external/EC-Bench/` reference.

```
src/
├── ecbench/                          # Phase B: Exact EC-Bench Reproduction Layer
│   ├── __init__.py
│   ├── metrics.py                    # Exact Levels 1-4 MultiLabelBinarizer F1/P/R, Coverage, Agreement
│   └── preprocessing.py              # Bug-fixed split verification, zero-overlap checks, FASTA I/O
│
├── data_provenance/                  # Module A: Data & Provenance Layer
│   ├── hf_stream.py                  # Hugging Face streaming loader (no multi-GB tarball downloads)
│   ├── uniprot_manifest.py           # Versioned split manifests + SHA256 checksums
│   └── negative_controls.py          # Curated non-enzyme & non-PET-hydrolase control sets
│
├── sequence_prep/                    # Module B: Sequence Preprocessing & Homology Filtering
│   └── identity_splits.py            # 30%, 50%, 70%, 90%, 100% MMseqs2/alignment splitters + Pfam holdouts
│
├── plm_embeddings/                   # Module C: Protein Language Model Embeddings
│   └── esm_encoder.py                # ESM-2 (35M/650M) mean/residue-level embedding extractor (Kaggle GPU)
│
├── structure_features/               # Module E: AlphaFold / PDB Structure Feature Extraction
│   ├── contact_graph.py              # CA-CA distance/contact maps & secondary-structure/RSA features
│   └── active_site.py                # M-CSA catalytic triad / pocket geometry descriptors
│
├── gating/                           # Module F: Enzyme / Non-Enzyme Discrimination
│   └── enzyme_classifier.py          # Calibrated binary gate (AUROC, AUPRC, ECE, FDR)
│
├── reaction_analysis/                # Module G: Substrate & Reaction Analysis
│   └── reaction_sim.py               # RDKit reaction structural fingerprints + substrate Morgan/ChemBERTa
│
├── uncertainty/                      # Module H: Uncertainty & Calibration
│   ├── calibration.py                # Temperature scaling, isotonic calibration, ECE/Brier
│   └── abstention.py                 # Conformal / entropy / OOD-distance abstention thresholds
│
├── engineering/                      # Module I: Mutation & Sequence Design Experiments
│   ├── zero_shot_pll.py              # ESM-2 masked marginal log-likelihood mutation scoring
│   └── inverse_folding.py            # ProteinMPNN active-site-preserving sequence optimization
│
└── evaluation/                       # Module J: Independent Evaluation & Experiment Registry
    ├── registry.py                   # Logs config, seed, dataset version, checkpoint, hardware, peak VRAM, commit
    └── error_analysis.py             # Per-EC-class, per-identity-bin, bootstrap CI, & failure taxonomy
```
