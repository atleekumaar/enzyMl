# AITHYRA Bioremediation Extensions: *De Novo* Triad-Scaffolding & `AutoDock Vina` Docking

## 1. *De Novo* Sequence Scaffolding (Only Catalytic Triad Fixed)

**Kaggle Kernel:** `atulshukla2072/aithyra-denovo-scaffold` (T4 GPU, `155.19 s`, seed `42`)  
**Raw Registry:** [`reports/kaggle_denovo_scaffold/denovo_scaffold_registry.json`](kaggle_denovo_scaffold/denovo_scaffold_registry.json)  
**Protocol:** Redesigned all non-triad scaffold positions (`262 / 265` residues) via `ProteinMPNN` (`T=0.15`) keeping **only `Ser160-Asp206-His237` fixed**, then refolded with `facebook/esmfold_v1` (`float32`).

| Design | Seq Identity vs. WT | Triad Preserved | Mean pLDDT | Triad pLDDT | Triad CA-RMSD |
|---|---:|:---:|---:|---:|---:|
| WT *Is*PETase | `100.0%` | Yes | `0.9332` | `0.9630` | `0.0000 Å` |
| **`DeNovo_TriadScaffold_1`** | `49.06%` | **Yes** | `0.9138` | `0.9486` | **`0.1309 Å`** |
| **`DeNovo_TriadScaffold_2`** | `47.92%` | **Yes** | `0.9230` | `0.9434` | **`0.0946 Å`** |
| **`DeNovo_TriadScaffold_3`** | `49.43%` | **Yes** | `0.9162` | `0.9300` | **`0.1407 Å`** |

---

## 2. Quantitative `AutoDock Vina` Docking (`BHET` & `MHET`)

**Kaggle Kernel:** `atulshukla2072/aithyra-vina-docking` (T4 GPU, `459.87 s`, seed `42`)  
**Raw Registry:** [`reports/kaggle_vina/vina_docking_registry.json`](kaggle_vina/vina_docking_registry.json)  
**Protocol:** Refolded Native WT and `ProteinMPNN` 53-site pocket designs with `facebook/esmfold_v1`, then docked `BHET` and `MHET` (`20×20×20 Å` box centered on `Ser160-Asp206-His237`, `exhaustiveness=8`).

| Refolded Receptor | `BHET` Vina Score (kcal/mol) | `MHET` Vina Score (kcal/mol) | Steric Interpretation (Rigid Apo) |
|---|---:|---:|---|
| `Native_WT` | `+19.76` | `+14.08` | Apo sidechain steric clash |
| `MPNN_Design_1` | `+19.82` | `+15.64` | Apo sidechain steric clash |
| `MPNN_Design_2` | `+25.15` | `+20.65` | Apo sidechain steric clash |
| **`MPNN_Design_3`** | **`-1.164`** | **`-0.536`** | **Favorable / Non-Clashing Fit** |

- **Scientific Takeaway:** Under rigid `ESMFold` apo-pocket docking, `MPNN_Design_3` is the only candidate achieving favorable negative binding affinities for both `BHET` (`-1.164 kcal/mol`) and `MHET` (`-0.536 kcal/mol`).
