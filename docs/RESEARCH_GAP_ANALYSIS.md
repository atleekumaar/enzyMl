# Research Gap Analysis (C1–C7)

This analysis synthesizes structural, methodological, and biological gaps identified in `external/EC-Bench` against current protein ML literature.

---

## C1. Generalization and Data Leakage
- **Gap in EC-Bench:** Although `run_mmseqs2.sh` clusters at 100%, 90%, 70%, 50%, and 30%, the published evaluation (`results_*.csv`) only evaluates **100%** and **30%** thresholds—omitting the 50%, 70%, and 90% curve and omitting family-level (e.g., Pfam/CATH) and taxonomic holdouts. Furthermore, pLM-based models (CLEAN using ESM-1b, EnzBERT, ProteinBERT) were pretrained on UniRef50/UniParc/BFD datasets that post-date 2018-02 or overlap with Swiss-Prot 2023-01, creating **pretraining-to-test contamination** risks. No confidence intervals (e.g., bootstrap CIs) or per-EC-class/per-family breakdowns are reported.
- **Research Opportunity:** Systematic homology-decay profiling (30% / 50% / 70% / 90% / 100%) with bootstrap confidence intervals and Pfam/taxonomic holdouts.

## C2. Enzyme / Non-Enzyme Discrimination
- **Gap in EC-Bench:** `data_preprocessing.py` removes all sequences with `ec_number == '-'` (`train = train[train.ec_number != '-']`). Thus, almost all evaluated models (except ECPred's `non Enzyme` class) are forced into a closed-world assumption where every query protein is presumed to be an enzyme.
- **Scientific Risk:** In real-world metagenomic or genome-wide enzyme discovery (e.g., bioremediation), >70–80% of sequences are non-enzymes, leading to severe **false discovery rates (FDR)**. Importantly, Swiss-Prot proteins lacking an EC number are *not* all confirmed non-enzymes (many are uncharacterized or non-catalytic binding proteins); negative sets require careful curation (e.g., reviewed non-catalytic domains, structural/GO `molecular_function` exclusions, avoiding `hypothetical`/`uncharacterized` proteins).
- **Research Opportunity:** Two-stage calibrated enzyme/non-enzyme gating evaluated via AUROC, AUPRC, ECE/Brier calibration, and FDR.

## C3. Multi-Label and Hierarchical Prediction
- **Gap in EC-Bench:** Models are trained with flat cross-entropy (EnzBERT, ProteinBERT) or flat contrastive distance (CLEAN) and evaluated independently at levels 1–4. Hierarchical consistency (e.g., ensuring `1.2.99.10` implies `1.2.99.-`, `1.2.-.-`, `1.-.-.-`) is not enforced during training or inference, and partial EC annotations (`x.y.z.-`) are excluded during training (`specific_ecs` filtering).
- **Research Opportunity:** Hierarchical multi-label loss functions (e.g., hierarchical focal/BCE loss or hyperbolic/tree-structured embeddings) vs. flat vs. retrieval-based methods.

## C4. Uncertainty-Aware Prediction & Abstention
- **Gap in EC-Bench:** `results.ipynb` uses ad-hoc thresholding (`max_prob > 0.8` -> `> 0.5`, or per-class F1 grid search `huristics`), without probability calibration (temperature scaling, isotonic regression), out-of-distribution (OOD) detection, or selective abstention. In `results.ipynb`, when no class passes threshold, it forces `argmax`—preventing abstention on novel/non-enzyme sequences.
- **Research Opportunity:** Calibrated conformal prediction / ensemble disagreement / OOD scoring to separate **model confidence** from **biological certainty** and enable principled abstention.

## C5. Sequence + Structure Integration
- **Gap in EC-Bench:** Ironically, `data_preprocessing.py` and `create_train_test_data.py` explicitly filter both train and test sets to proteins with AlphaFold v4 PDBs (`train_having_3d.fasta`, `test_having_3d.fasta`) and extract `N, CA, C, O` coordinates (`swissprot_coordinates.json`)—yet **none of the 10 benchmarked models use 3D structure**!
- **Literature Context:** Structure-aware models (e.g., DeepFRI, GearNet, SaProt, ESM-3) show that 3D active-site geometry and fold conservation persist below the "twilight zone" (<30% sequence identity) where sequence-only homology fails.
- **Research Opportunity:** Sequence-only (ESM-2) vs. structure-only (AlphaFold2/v4 graph/distance/pocket features) vs. sequence+structure fusion specifically benchmarked on `<30%` identity proteins.

## C6. Substrate Specificity and Reaction Prediction
- **Gap in EC-Bench:** EC numbers group enzymes by *general reaction class*, not exact *substrate specificity* (two enzymes with the same 4-digit EC can act on different substrates, and plastic/pollutant-degrading enzymes often have promiscuous activities not captured by EC alone). EC-Bench uses RDKit reaction fingerprints on ECReact SMILES only as a *post-hoc* evaluation metric (Tasks 2–3), not as a predictive input or conditioning signal.
- **Research Opportunity:** Enzyme–substrate compatibility modeling (e.g., ESP, UniKP, ReactZyme-style protein + Morgan/ChemBERTa substrate representations) on datasets with experimentally verified substrate/kinetics provenance (BRENDA, Sabio-RK, M-CSA, PlasticDB/PAZy).

## C7. Protein Engineering and Sequence Design
- **Gap in EC-Bench:** EC-Bench is purely diagnostic (annotation) and does not connect function prediction to **sequence design or optimization**.
- **Model Landscape Survey:**

| Model Family | Primary Capability | License | Compute / Input / Output | Key Scientific Limitations |
|---|---|---|---|---|
| **ESM-2** (650M–15B) | Masked pLM embeddings & zero-shot mutation likelihoods (PLL) | MIT | 1x T4/P100 GPU (650M); Seq -> Embeddings / Logits | Sequence-only; no explicit 3D active-site constraints |
| **ESM-3** (1.4B open) | Multimodal (seq + struct + function) generative pLM | EvolutionaryScale Community License (non-commercial / research) | 16–24+ GB VRAM; Seq/Struct/Function tokens -> Designed Seq/Struct | Strict license terms for larger weights; generated sequences require stability/activity filtering |
| **ProteinMPNN** | Structure-conditioned inverse folding (sequence design) | MIT | Very fast on 1x GPU or CPU; 3D Backbone -> Sequences | Requires accurate backbone; does not model substrate/catalysis directly without active-site fixing |
| **RFdiffusion** | De novo 3D backbone / motif-scaffolding generation | BSD-3-Clause | High GPU (A100/V100, slow diffusion); Motif/Target -> 3D Backbone | Generates backbones only (needs ProteinMPNN + AF2/ESMFold); high compute |
| **AlphaFold2 / ESMFold** | 3D structure prediction & pLDDT confidence | Apache-2.0 (AF2 weights CC-BY-4.0) / MIT (ESMFold) | ESMFold: 1x T4/V100; AF2: MSA + GPU; Seq -> 3D PDB + pLDDT | Foldability (pLDDT) != catalytic activity; insensitive to single-point catalytic knockouts |
| **DeepFRI** | GCN on 3D contact maps + LSTM seq features -> GO/EC | BSD-3-Clause | Lightweight GPU/CPU; Seq + PDB/Contact Map -> GO/EC | Older LSTM backbone; superseded by ESM-2 + GNN/3D-aware transformers |

- **Critical Constraint:** Computational generation/scoring (pLDDT, ESM-2 log-likelihood, ProteinMPNN score) only provides *in silico* prioritization—never proof of catalytic functionality without wet-lab assay validation.
