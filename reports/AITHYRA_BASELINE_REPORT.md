# AITHYRA Baseline Integration & Mutation Scoring Report

**Kernel:** `atulshukla2072/aithyra-squidly-petase-mutation` (v2)  
**Hardware:** Kaggle Tesla T4 GPU (15.64 GB VRAM), `seed = 42`, runtime `82.78s`  
**Raw Registry:** `reports/kaggle_aithyra_v2/aithyra_mutation_registry.json`

---

## 1. `Squidly` (`WRiegs/Squidly`) Integration & Compute Findings
- **Installation:** `pip install git+https://github.com/WRiegs/Squidly.git` succeeded (`installed: true`).
- **CLI Commands:** `squidly install` (downloads pretrained weights) and `squidly run <fasta> <out_dir>`.
- **Compute Constraint Discovered:** Executing `squidly run` failed with:
  `ERROR: your ESM model must be one of esm2_t36_3B_UR50D esm2_t48_15B_UR50D`
  (and `EmbedESM3` / `Boltz` / `Chai` / `Vina` require optional `esm` / `docko` packages).
- **Implication:** Full `Squidly` inference requires **ESM-2 3B** (or **15B**) + `squidly install` weights (~6–12+ GB), making UniProt/M-CSA active-site annotations + lightweight pocket geometry the practical CPU/single-T4 fallback unless a larger GPU / fp16 3B run is explicitly scheduled.

---

## 2. `ESM-2 650M` Masked Marginal PLL on `EnzEngDB V6` (New-to-Nature Directed Evolution)
Evaluated `facebook/esm2_t33_650M_UR50D` (`fp16`) on `n = 36` single-point variants across `15` scaffolds (`Pf(NMB)`, `Tm9D8*-E105G`, `Pf2B9-E104G`, `Rma-cyt-c-M100D`, `Pf(β-Me)_L161S`, etc.) from `fhalab/EnzymeEngineeringDB/data/protein-evolution-database_V6.csv`:
- **Spearman $\rho$ (Measured `TTN` / `% activity` vs. `ESM-2 650M PLL`):** **`-0.1759`**
- **Scientific Finding:** On *new-to-nature* directed-evolution reactions, unconstrained evolutionary pLM likelihoods fail to correlate positively with measured catalytic activity—confirming empirically that **pLM likelihood $\neq$ enzymatic activity** and motivating substrate-conditioned + active-site-aware models.

---

## 3. `ESM-2 650M` + Catalytic-Site Gating on *Is*PETase (`A0A0K8P6T7`)
On `n = 10` *Is*PETase variants (`7` experimentally beneficial vs. `3` catalytic triad knockouts `S160A`, `D206A`, `H237A`) with AlphaFold 3D pocket features:
- **AUROC (Beneficial vs. Knockout):** `1.0` (both unconstrained & constrained)
- **Spearman $\rho$:** `0.7977` (unconstrained) $\rightarrow$ **`0.8076`** (catalytic-site-gated + pocket-weighted)
- **Key Observation:** `W159H` (`-1.6680`) and `S121E` (`-3.8385`) receive negative `ESM-2 PLL` despite being experimentally beneficial for PET hydrolysis.
