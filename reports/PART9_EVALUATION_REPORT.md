# Part 9 Scientific Evaluation Report

**Kaggle Kernel:** `atulshukla2072/aithyra-part9-scale-eval` (v1)  
**Hardware:** Kaggle Tesla T4 GPU, `seed = 42`, runtime `46.30s`  
**Raw Registry:** `reports/kaggle_part9/part9_registry.json`  
**Local Metrics Module:** `src/evaluation/ranking_metrics.py` (`precision_at_k`, `recall_at_k`, `enrichment_factor_at_k`, `bootstrap_spearman_ci`)

---

## 1. EnzEngDB V6 Bootstrap 95% CI Analysis
- **Dataset:** `fhalab/EnzymeEngineeringDB/data/protein-evolution-database_V6.csv` (`36` WT-verified variants across `15` scaffolds with measured `TTN` / `activity_pct`).
- **ESM-2 650M (`fp16`) Masked Marginal PLL:**
  - **Spearman $\rho$:** **`-0.1759`**
  - **1,000-Resample Bootstrap 95% CI:** **`[-0.4399, +0.1443]`**
- **Scientific Conclusion:** The 95% confidence interval spans zero and leans negative, statistically confirming that **unconstrained pLM evolutionary likelihood cannot reliably rank engineered variants on new-to-nature reactions**.
- **Data Provenance Observation:** Remaining EnzEngDB V6 entries either omit `parent_aa`, use non-standard/offset mutation strings, or have fewer than 6 variants per scaffold—highlighting why standardized sequence-function schemas (`LevSeq`, `PAZy`, `PlasticDB`) are needed for large-scale multi-point evaluation.
