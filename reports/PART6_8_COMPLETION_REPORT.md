# Parts 6, 7, and 8 Completion Report

**Kaggle Kernel:** `atulshukla2072/aithyra-part6-8-mpnn-opt` (v1)  
**Hardware:** Kaggle Tesla T4 GPU, `seed = 42`, runtime `85.66s`  
**Raw Registry:** `reports/kaggle_part6_8/part6_8_registry.json`

---

## 1. Part 6 — Module C: `EnzEngDB V6` Mutation Effect Analysis
- Evaluated `ESM-2 650M` (`fp16`) masked marginal PLL on all clean single-point variants in `fhalab/EnzymeEngineeringDB/data/protein-evolution-database_V6.csv` (`n = 36` across `15` scaffolds; most EnzEngDB entries are multi-point variants).
- **Pooled Spearman $\rho$:** `-0.1759` — confirming that on *new-to-nature* directed-evolution reactions, unconstrained evolutionary likelihood does not track measured `TTN` / `% activity`.

---

## 2. Part 7 — Module D: `ProteinMPNN` Active-Site-Preserving Pocket Design
- Executed `dauparas/ProteinMPNN` (`v_48_020`, `T = 0.1`, `seed = 42`) on AlphaFold PDB `A0A0K8P6T7` (*Is*PETase):
  - **Designed Positions (`4–12 Å` around `[160, 206, 237]`):** `53`
  - **Fixed Positions (including catalytic triad `[160, 206, 237]`):** `237`
  - **Generated Variants:** `8` sequences, **`100%` catalytic triad preservation** (`all_catalytic_preserved = True`)
  - **MPNN Pocket NLL:** Improved from `1.4309` (native) to **`0.6913–0.7327`** (`seq_recovery = 0.4528–0.5094`).
  - *Guardrail:* Designs are computational candidates only (`status = computational_candidate_unvalidated`), requiring wet-lab expression and PET-hydrolysis assays before claiming functional improvement.

---

## 3. Part 8 — Module E: Iterative Optimization Loop (Round 1)
- Scored *Is*PETase pocket variants with catalytic-site gating (`R280A: +1.4123`, `S238F: +0.2812`, `D186H: -0.4331`, `N233K: -0.9446`, `W159H: -1.6680`, `S160A: -10.0000`), ready for multi-round experimental feedback ingestion via `src/optimization/iterative_loop.py`.
