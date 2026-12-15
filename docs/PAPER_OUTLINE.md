# Paper Outline & Research Proposal

## Working Title
**Beyond Closed-World Enzyme Annotation: Uncertainty-Aware Sequence–Structure Fusion for Low-Homology EC Prediction and PET-Hydrolase Discovery**

---

## 1. Abstract (Structured)
- **Problem:** Existing EC predictors benchmarked in EC-Bench fail sharply below 30% sequence identity, assume a closed world where all inputs are enzymes, lack calibrated abstention, and ignore AlphaFold 3D structures despite filtering datasets for 3D availability.
- **Approach:** We reproduce EC-Bench cleanly, introduce a two-stage calibrated enzyme/non-enzyme gate + sequence–structure (ESM-2 + AlphaFold contact/pocket) fusion model with conformal abstention, and apply it to PET-degrading enzyme discovery and thermostability mutation prioritization.
- **Validation:** Evaluated across 30%/50%/70%/90%/100% sequence identity splits, Swiss-Prot temporal holdouts, Price-149, and experimentally characterized PAZy/PlasticDB PETases vs. non-PET-active $\alpha/\beta$-hydrolase negative controls.

## 2. Introduction
1. Limitations of sequence-only EC annotation in the "twilight zone" (<30% identity).
2. The closed-world trap: high false discovery rates when applied to unannotated metagenomes.
3. Why EC numbers alone do not guarantee pollutant-specific activity (e.g., PET hydrolysis).

## 3. EC-Bench Reproduction & Audit (Phase A–B)
1. Repository audit findings (preprocessing bugs, legacy dependency decay, missing reaction/probability artifacts).
2. Re-verified baseline comparison across 10 models + 3 ensembles (`test_ec` [468], `price-149` [149]).
3. Hugging Face streaming + Kaggle GPU baseline reproduction.

## 4. Proposed Method (Phase C–F)
1. **Stage 1 — Calibrated Enzyme/Non-Enzyme Gate:** Curated reviewed non-catalytic controls; AUROC/AUPRC/ECE/FDR evaluation.
2. **Stage 2 — Sequence + AlphaFold Structure Fusion:** ESM-2 embeddings fused with 3D CA-contact/pocket descriptors, trained with hierarchical EC consistency.
3. **Stage 3 — Uncertainty & Abstention:** Temperature scaling + conformal / OOD distance thresholding to separate model confidence from biological certainty.
4. **Stage 4 — PET-Hydrolase Discovery & Mutation Prioritization:** Active-site triad preservation + ESM-2 masked marginal scoring + ProteinMPNN design ranking against experimentally measured $T_m$ and activity datasets.

## 5. Experimental Plan & Ablation Matrix
- **Ablation 1:** Sequence-only (ESM-2) vs. Structure-only vs. Sequence+Structure across 30%/50%/70%/90%/100% identity.
- **Ablation 2:** Flat vs. Hierarchical loss on EC levels 1–4.
- **Ablation 3:** Uncalibrated `argmax` vs. Temperature-scaled vs. Conformal abstention (Risk–Coverage curves).
- **Ablation 4:** PETase vs. non-PET-active cutinase/esterase discrimination (AUROC/AUPRC + top-$k$ enrichment).

## 6. Limitations & Ethical/Scientific Guardrails
- Computational predictions (pLDDT, PLL, EC confidence) prioritize candidates but do **not** prove catalytic function without wet-lab biochemical assays.
