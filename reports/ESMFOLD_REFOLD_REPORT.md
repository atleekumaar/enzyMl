# ESMFold Refolding Validation Report (`ProteinMPNN` *Is*PETase Designs)

**Kaggle Kernel:** `atulshukla2072/aithyra-esmfold-refold-mpnn` (v1)  
**Hardware:** Kaggle Tesla T4 GPU, `seed = 42`, runtime `190.33s`  
**Folding Model:** `facebook/esmfold_v1` (`fp16` trunk, `chunk_size = 64`)  
**Reference Structure:** AlphaFold DB `AF-A0A0K8P6T7-F1`  
**Raw Registry:** `reports/kaggle_esmfold/esmfold_refold_registry.json`

---

## 1. Refolding Results (Native vs. Top 3 `ProteinMPNN` Pocket Designs)

| Variant | MPNN Pocket NLL | Triad Preserved | Triad CA-RMSD (`160, 206, 237`) | Global CA-RMSD (incl. N-term tail) | Mean pLDDT | Pocket pLDDT (`4–12 Å`) |
|---|---:|:---:|---:|---:|---:|---:|
| **Native *Is*PETase** | 1.4309 | Yes | `0.091 Å` | `11.450 Å` | 0.96 | 0.98 |
| **Design #1** (`sample=1`) | 0.7232 | Yes | **`0.095 Å`** | `11.361 Å` | 0.95 | **0.97** |
| **Design #2** (`sample=2`) | 0.7186 | Yes | **`0.109 Å`** | `11.320 Å` | **0.96** | **0.98** |
| **Design #3** (`sample=3`) | **0.6913** | Yes | **`0.113 Å`** | `11.308 Å` | **0.96** | **0.97** |

### Scientific Takeaway
- All 3 `ProteinMPNN` pocket-redesigned *Is*PETase variants (`53` redesigned pocket residues) refold with **sub-0.12 Å catalytic triad CA-RMSD** (`0.095–0.113 Å`) and **0.97–0.98 pocket pLDDT**, matching native *Is*PETase (`0.091 Å`, `0.98` pLDDT).
- *(Global CA-RMSD of `~11.3 Å` across both native and designs reflects the flexible N-terminal signal-peptide tail in full-length `AF-A0A0K8P6T7-F1`.)*
- *Guardrail:* Structural refoldability (pLDDT / triad RMSD) is a necessary *in silico* plausibility filter, not proof of catalytic activity without wet-lab PET hydrolysis assays.
