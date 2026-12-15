# Phase D & E: Research Proposals Ranking & Bioremediation Track

## 1. Evaluation Matrix for the 8 Candidate Research Extensions (Phase D)

Scored 1 (Low/Poor) to 5 (High/Strong) across the 8 required criteria:

| # | Proposal | Novelty | Bio Sig. | Data Avail. | Val. Avail. | Compute Efficiency | Reprod. | Student Feasibility | Eng./Biorem. Relevance | **Total (/40)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Uncertainty-aware enzyme discovery for low-homology (<30%) sequences** | 4 | 5 | 5 | 4 | 5 | 5 | 5 | 4 | **37** |
| **2** | **Sequence + AlphaFold structure fusion for low-homology EC prediction** | 4 | 5 | 5 | 4 | 4 | 5 | 5 | 4 | **36** |
| **3** | **Catalytic residue-aware enzyme function prediction (M-CSA + pLM)** | 4 | 5 | 4 | 4 | 4 | 4 | 4 | 4 | **33** |
| **4** | **Substrate-conditioned enzyme candidate prioritization** | 4 | 5 | 3 | 3 | 4 | 4 | 3 | 5 | **31** |
| **5** | **Mutation prioritization for improving enzyme stability or activity** | 3 | 4 | 4 | 4 | 4 | 4 | 4 | 5 | **32** |
| **6** | **Pollutant-specific enzyme discovery (PET plastic degradation)** | 4 | 5 | 4 | 4 | 5 | 5 | 5 | 5 | **37** |
| **7** | **Structure-conditioned protein sequence optimization (ProteinMPNN + ESM-2)** | 3 | 4 | 4 | 3 | 4 | 4 | 4 | 5 | **31** |
| **8** | **End-to-end discovery -> function -> design workflow** | 4 | 5 | 3 | 3 | 3 | 3 | 3 | 5 | **29** |

### Recommended Top Two Extensions
1. **Track 1 (Core Methodological Contribution): Uncertainty-Aware Sequence + Structure Fusion for Low-Homology Enzyme Discovery** (combining Proposals #1 + #2).
   - *Why:* Directly addresses the two largest gaps in EC-Bench: (a) EC-Bench already filters to AlphaFold v4 PDBs yet zero baseline models use 3D structure; (b) EC-Bench drops non-enzymes and forces `argmax` without calibration/abstention. Combining ESM-2 sequence embeddings with lightweight AlphaFold 3D distance/pocket features + conformal/temperature-scaled abstention is novel, reproducible on a single Kaggle GPU, and directly testable on `<30%` identity splits.
2. **Track 2 (Translational Application — Phase E): PET Plastic Degradation Enzyme Discovery & Thermostability Mutation Prioritization** (combining Proposals #6 + #5).
   - *Why:* Among bioremediation candidates, **PET (polyethylene terephthalate) degradation** has the strongest experimentally characterized benchmark data.

---

## 2. Phase E — Bioremediation Track Assessment

| Pollutant | Key Known Enzymes | Experimental Datasets & Provenance | Structures | Activity / Stability Data | Negative Controls | Verdict |
|---|---|---|---|---|---|---|
| **PET Plastic** | *Ideonella sakaiensis* PETase, MHETase, LCC (Leaf-branch compost cutinase), *Thermobifida fusca* cutinases (TfCut2), Fast-PETase, HotPETase | **PAZy** (Plastics-Active Enzymes DB), **PlasticDB**, **PMBD**, UniProt reviewed PET hydrolases | High coverage in PDB (e.g., `6EQE`, `5XJH`, `4EB0`, `7SH6`) + AlphaFold | Yes — melting temp ($T_m$), TPA/MHET release assays, Sonnendecker/Tournier/Lu et al. engineering variants | Non-PET-active homologous $\alpha/\beta$-hydrolases & esterases (crucial: EC 3.1.1.101 / 3.1.1.74 alone does *not* prove PETase activity) | **Selected (Strongest)** |
| **Polyurethane (PUR)** | PueA, PueB, PudA, polyester-polyurethane esterases | PlasticDB / PAZy (smaller, heterogeneous substrate definitions: polyester vs. polyether PUR) | Partial PDB / AlphaFold | Sparse, inconsistent assay units | Non-degrading esterases | Secondary |
| **Organophosphates** | *Brevundimonas diminuta* PTE/OPH, OpdA, SsoPox | BRENDA, M-CSA, UniProt | Good (`1HZY`, `2VC5`) | Moderate $k_{\text{cat}}/K_m$ data | Non-PTE amidohydrolases | Viable, smaller ecosystem |
| **Hydrocarbons** | AlkB alkane hydroxylases, CYP153, NahAc naphthalene dioxygenases | AromaDeg, MetaCyc, UniProt | Membrane-bound AlkB poorly resolved | Sparse kinetic comparability | Non-alkane monooxygenases | Hardest for clean negative controls |

### Critical Scientific Guardrail for PET Bioremediation
An EC number (e.g., `3.1.1.101` poly(ethylene terephthalate) hydrolase or `3.1.1.74` cutinase) is **neither necessary nor sufficient** to prove PET-degrading activity—many homologous cutinases/lipases share the $\alpha/\beta$-hydrolase fold and Ser-His-Asp catalytic triad without measurable activity on crystalline PET at $T_g$ (~65–75 °C). Therefore, our pipeline must separate:
1. **Stage 1:** Calibrated Enzyme vs. Non-Enzyme gating
2. **Stage 2:** Sequence + Structure EC prediction with abstention
3. **Stage 3:** PET-hydrolase-specific active-site/thermostability scoring against confirmed non-PET-active esterase/cutinase negative controls.
