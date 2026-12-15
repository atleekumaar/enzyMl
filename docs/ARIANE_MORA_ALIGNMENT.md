# AITHYRA Alignment, Research Landscape & Proposed Contribution

**Target Group:** Ariane Mora's AI Driven Enzyme Discovery Group, AITHYRA (`https://www.aithyra.at/research/groups/ariane-mora`)  
**Summer School Focus:** *ML-Guided Engineering of De Novo Designed Enzymes for Bioremediation*

---

## 1. Strategic Alignment with Ariane Mora's Group
Ariane Mora's research centers on **bridging computational enzyme discovery and wet-lab-ready protein engineering**—specifically moving beyond coarse EC annotation toward **catalytic mechanism preservation, substrate/transformation specificity, thermostability, and pollutant bioremediation** (e.g., `Enzyme-tk` / `Func-e` / `Oligopoolio` for pollutant-degrading enzymes).

Currently, `enzyMl` covers **enzyme-level screening and calibrated EC abstention** (`src/gating/`, `src/uncertainty/`), which is a strong *front-end filter*, but lacks **residue-level catalytic mechanism awareness**, **mutation effect prediction**, and **experimentally grounded bioremediation variant ranking**.

---

## 2. Research Landscape & Baseline Integration Matrix (Part 2)

| # | Tool / Resource | Capabilities & Architecture | Input / Output | Dataset / License / Compute | Limitations | Reuse vs. Do Not Duplicate |
|---|---|---|---|---|---|---|
| 1 | **EC-Bench** (`dsaeedeh/EC-Bench`) | Benchmarks 10 EC predictors across 3 tasks | Seq -> EC (1–4) | UniProt 2018/2023 + Price-149; **MIT**; CPU/GPU | Closed-world, no 3D usage, no mutation/substrate modeling | **Reuse** splits & metric harness (`src/ecbench/`); do not duplicate |
| 2 | **Squidly** (`WRiegs/Squidly`) | Sequence-only **catalytic residue** prediction using ESM-2 per-token embeddings + biology-informed contrastive learning | Seq -> Per-residue catalytic probability | M-CSA / Swiss-Prot catalytic sites; **Open-source (MIT/academic)**; 1x GPU/CPU | Sequence-only; does not directly predict mutation $\Delta\text{activity}$ or substrate binding | **Reuse/integrate** pretrained Squidly as catalytic-residue baseline; do not recreate its contrastive trainer |
| 3 | **Enzyme-tk** (`moragroup/enzyme-tk`) | Modular enzyme discovery & annotation pipeline (`annotate-e`, `Func-e`, `Oligopoolio`) | Sequences / transformations -> Screened candidates | UniProt/reactions; **Open-source**; CPU/GPU | Pipeline/toolkit rather than a mutation-effect or 3D pocket predictor | **Reuse** workflow interoperability & bioremediation screening framing; do not duplicate `annotate-e` |
| 4 | **LevSeq** (`fhalab/LevSeq`, *ACS Synth. Biol.* 2025) | Nanopore long-read sequencing + dual-barcoding for fitness landscapes | Mutant library reads -> Variant-function tables | Directed evolution libraries; **Open-source**; CPU | Experimental sequencing/QC pipeline, not a predictive ML model | **Reuse** published LevSeq variant-function datasets as ground-truth mutation benchmarks |
| 5 | **EnzymeEngineeringDB** (`fhalab/EnzymeEngineeringDB`) | Curated directed-evolution DB with ESM-3 + ChemBERTa2/RxnFP embeddings | Variant seq + reaction -> Engineering records | Published directed evolution campaigns; **Open-source**; CPU/GPU | Heterogeneous assay units across papers; sparse negative/detrimental reporting | **Reuse** curated variant-activity/stability records & split hygiene |
| 6 | **ESM-2 / ESM-3** | Masked pLM (ESM-2, **MIT**) & multimodal seq/struct/func generative pLM (ESM-3, **Community License**) | Seq (ESM-2) or multimodal tokens (ESM-3) -> Embeddings / logits / sequences | UniRef / multimodal; 1x T4 (`650M` fp16) to A100 (`ESM-3`) | Likelihood $\neq$ catalytic activity; ESM-3 commercial/weight restrictions | **Reuse** ESM-2 (`650M`) masked marginal PLL & embeddings |
| 7 | **ProteinMPNN** | Graph-based inverse folding on 3D backbone | 3D Backbone PDB -> Sequences + log-probs | PDB; **MIT**; Very fast on 1x T4/CPU | Fixed backbone assumption; needs active-site residue fixing | **Reuse** for active-site-preserving sequence scoring/design |
| 8 | **RFdiffusion** | SE(3) diffusion for de novo backbone / motif scaffolding | Motif/Target -> 3D Backbones | PDB; **BSD-3-Clause**; Heavy GPU (A100/V100) | Slow; backbones only; high compute | Defer unless compute permits; **not needed for scaffold mutation** |
| 9 | **AlphaFold / ESMFold** | 3D structure prediction + pLDDT | Seq -> 3D PDB + pLDDT | PDB/MSA; **Apache-2.0 / MIT**; GPU (`ESMFold` on T4) | Foldability (pLDDT) $\neq$ catalysis; insensitive to point knockouts | **Reuse** precomputed AlphaFold DB PDBs (`v4`/`v6`) |
| 10 | **DeepFRI** | GCN on 3D contact maps + LSTM -> GO/EC | Seq + PDB -> GO/EC | PDB/Swiss-Prot; **BSD-3-Clause**; Lightweight | Legacy LSTM; superseded by ESM-2 + geometric GNNs | Reference baseline only |

---

## 3. Literature & Dataset Gap Analysis (Especially vs. `Squidly` & `Enzyme-tk`)
1. **What `enzyMl` already found:** Global 14-D AlphaFold CA contact histograms did **not** beat ESM-2 (`0.6871` vs `0.6982` wF1 on `n=99`), proving global fold descriptors are too coarse for enzyme specificity.
2. **Gap vs. `Squidly`:** `Squidly` accurately identifies *which residues are catalytic* from sequence, and `Enzyme-tk` screens *candidate wild-type enzymes* for pollutant degradation—**neither** combines:
   - **Squidly's catalytic residue predictions + AlphaFold 3D pocket geometry** to define *active-site-constrained* representations, AND
   - **Mutation-effect ranking** (separating stability vs. catalytic activity, and testing whether preserving Squidly-predicted catalytic residues + pocket geometry improves zero-shot / few-shot variant prioritization over unconstrained ESM-2 likelihoods).
3. **Gap in PETase Bioremediation Datasets:** Existing EC models treat `3.1.1.101` / `GXSXG` as sufficient, yet both active PETases and inactive lipases/esterases share `GXSXG`. Meanwhile, deep mutational scanning / engineering datasets for PETases (e.g., *Is*PETase / LCC / Fast-PETase thermostability $T_m$ & TPA-release activity) and `LevSeq`/`EnzEngDB` provide real, experimentally measured variant labels—if separated cleanly by **sequence-identity / scaffold holdouts**.

---

## 4. Recommended ONE Feasible & Defensible Research Contribution

> **Proposed Contribution:** **Mechanistically Constrained Mutation Prioritization via Catalytic-Site Gating (`Squidly` + 3D Pocket Geometry + ESM-2/ProteinMPNN)**

### Core Hypothesis
Explicitly conditioning variant scoring on **(a) `Squidly`-predicted catalytic residue preservation**, **(b) local AlphaFold 3D active-site/pocket geometry** (distance to catalytic triad, local pLDDT, packing), and **(c) ESM-2 masked marginal / ProteinMPNN log-likelihoods**—coupled with **uncertainty-aware abstention**—significantly improves the ranking and enrichment of experimentally beneficial enzyme variants (and discriminates active PET hydrolases from non-PET-active $\alpha/\beta$-hydrolase controls) compared to unconstrained pLM likelihoods or EC-only baselines.

### Why This Single Contribution Is Optimal
1. **Directly aligned with Ariane Mora's AITHYRA group:** Connects `Enzyme-tk`-style discovery + `Squidly` catalytic site awareness + ML-guided bioremediation engineering (PET hydrolases).
2. **Builds directly on `enzyMl`'s existing verified modules:** Reuses `src/gating/`, `src/uncertainty/`, and `src/structure_features/` (upgrading from global 14-D CA to **local catalytic-pocket 3D features**).
3. **Avoids duplication:** Uses `Squidly` and `ESM-2`/`ProteinMPNN` as baselines/components rather than re-inventing them.
4. **Compute-feasible on Kaggle T4 (16 GB VRAM):** Uses cached AlphaFold PDBs + `ESM-2 650M` + `Squidly` inference (~10–20 min on T4).
5. **Scientifically falsifiable:** Tested with family/scaffold-level holdouts, Spearman $\rho$, Precision@K / Enrichment of beneficial variants, AUROC/AUPRC on curated PETase vs. non-PET-active controls, and bootstrap 95% CIs.

---

## 5. Proposed Next Experiment (Awaiting Approval Before Implementation)
1. **Phase 1 (Data Curation, CPU):** Curate (a) an experimentally labeled PETase vs. non-PET-active $\alpha/\beta$-hydrolase dataset (from PAZy/PlasticDB/literature DOIs, separating positive/negative/unknown) and (b) a controlled PETase/enzyme mutation benchmark (from `LevSeq`/`EnzEngDB`/published *Is*PETase & LCC $T_m$/activity variants).
2. **Phase 2 (Baselines, Kaggle T4):** Run `Squidly` catalytic residue prediction + `ESM-2 650M` masked marginal PLL on the curated scaffolds/variants, and compare against **Catalytic-Site-Constrained + Local 3D Pocket** scoring.
