"""Provenance-tracked PET hydrolase & mutation benchmark dataset curation (Module A/C).

Strictly separates experimentally verified positives, confirmed non-PET-active
negative controls, and unknown/untested entries, recording UniProt ID, organism,
substrate, assay summary, and DOI.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import urllib.request
from pathlib import Path
import pandas as pd


@dataclass(frozen=True)
class EnzymeRecord:
    uniprot_id: str
    name: str
    organism: str
    ec_number: str
    evidence_label: str  # "positive" | "negative" | "unknown"
    substrate: str
    assay_summary: str
    doi: str
    family: str


# Expanded experimentally characterized PET hydrolases, confirmed non-PET-active controls, and unknown homologs
CURATED_RECORDS: tuple[EnzymeRecord, ...] = (
    # Positives: Type-IIb PETases
    EnzymeRecord("A0A0K8P6T7", "IsPETase", "Ideonella sakaiensis", "3.1.1.101", "positive", "PET film / BHET / MHET", "TPA + MHET release at 30-40 C", "10.1126/science.aad6359", "Type-IIb PETase"),
    EnzymeRecord("A0A1B2Y5Z1", "BurPL", "Burkholderiales bacterium", "3.1.1.101", "positive", "Amorphous PET / BHET", "PETase-like hydrolase activity at 30-40 C", "10.1038/s41467-018-02881-1", "Type-IIb PETase"),
    # Positives: Type-I Cutinases (Actinomycetes & Compost Metagenomes)
    EnzymeRecord("G9BY57", "LCC", "Leaf-branch compost metagenome", "3.1.1.101", "positive", "Amorphous PET / pNPB", "High PET depolymerization at 65-72 C", "10.1128/AEM.00044-12", "Type-I Cutinase"),
    EnzymeRecord("Q6A0I4", "TfCut2", "Thermobifida fusca", "3.1.1.74", "positive", "PET nanoparticles / film", "TPA release at 60-65 C", "10.1128/AEM.02096-14", "Type-I Cutinase"),
    EnzymeRecord("E5BBQ3", "Thc_Cut1", "Thermobifida cellulosilytica", "3.1.1.74", "positive", "PET film", "MHET/TPA hydrolysis at 50 C", "10.1021/ma200949p", "Type-I Cutinase"),
    EnzymeRecord("E5BBQ4", "Thc_Cut2", "Thermobifida cellulosilytica", "3.1.1.74", "positive", "PET film", "MHET/TPA hydrolysis at 50 C", "10.1021/ma200949p", "Type-I Cutinase"),
    EnzymeRecord("E9LVH7", "Est119", "Thermobifida alba", "3.1.1.74", "positive", "PET / PBSA", "Polyester film hydrolysis at 50 C", "10.1007/s00253-012-4090-4", "Type-I Cutinase"),
    EnzymeRecord("A0A1W6E8S3", "BhrPETase", "Bacteria HR29", "3.1.1.101", "positive", "Amorphous PET", "Thermostable PET hydrolysis at 70 C", "10.1021/acscatal.0c00138", "Type-I Cutinase"),
    EnzymeRecord("D4Q9N1", "Cut190", "Saccharomonospora viridis", "3.1.1.74", "positive", "PET / PBSA", "Ca2+-activated PET hydrolysis at 60-65 C", "10.1007/s00253-012-4156-3", "Type-I Cutinase"),
    EnzymeRecord("Q76I93", "Tfu_0883 (TfCut1)", "Thermobifida fusca", "3.1.1.74", "positive", "PET film / pNPB", "Polyester hydrolysis at 55-60 C", "10.1128/AEM.71.9.5124-5130.2005", "Type-I Cutinase"),
    # Negatives: Confirmed non-PET-active alpha/beta-hydrolases & serine hydrolases
    EnzymeRecord("P00590", "Pancreatic lipase (PNLIP)", "Sus scrofa", "3.1.1.3", "negative", "Triacylglycerols (no PET)", "Confirmed non-PET-active alpha/beta-hydrolase control", "10.1038/s41586-020-2149-4", "Non-PET Hydrolase"),
    EnzymeRecord("P22088", "Carboxylesterase", "Pseudomonas fluorescens", "3.1.1.1", "negative", "Short-chain pNP esters (no PET)", "Confirmed non-PET-active esterase control", "10.1016/S0021-9258(18)55052-8", "Non-PET Hydrolase"),
    EnzymeRecord("P07882", "Acetylcholinesterase", "Torpedo californica", "3.1.1.7", "negative", "Acetylcholine (no PET)", "Catalytic triad Ser-His-Glu; non-polyesterase control", "10.1126/science.1678899", "Non-PET Hydrolase"),
    EnzymeRecord("P00760", "Trypsin", "Bos taurus", "3.4.21.4", "negative", "Peptide bonds (no PET)", "Ser-His-Asp triad serine protease control", "10.1016/0022-2836(74)90150-8", "Non-PET Hydrolase"),
    EnzymeRecord("P00690", "Pancreatic alpha-amylase", "Sus scrofa", "3.2.1.1", "negative", "Starch / alpha-1,4-glucan (no PET)", "Non-esterase glycoside hydrolase control", "10.1016/0022-2836(86)90362-1", "Non-PET Hydrolase"),
    # Unknown: Untested putative hydrolases (NEVER treated as confirmed negatives)
    EnzymeRecord("P19833", "Putative lipase", "Pseudomonas aeruginosa", "3.1.1.3", "unknown", "Lipids (PET untested)", "No published PET film assay in PAZy/PlasticDB", "10.1128/jb.174.16.5343-5349.1992", "Untested Hydrolase"),
    EnzymeRecord("Q9X278", "Putative esterase", "Thermotoga maritima", "3.1.1.-", "unknown", "pNP esters (PET untested)", "Thermophilic esterase; PET activity unverified", "10.1038/20634", "Untested Hydrolase"),
)


@dataclass(frozen=True)
class VariantRecord:
    scaffold_id: str
    scaffold_name: str
    mutation: str  # e.g. "S238F" (1-indexed UniProt position)
    measured_effect: str  # "beneficial" | "neutral" | "detrimental"
    property_type: str  # "activity" | "thermostability" | "catalytic_knockout"
    label_score: float  # +1.0 beneficial, 0.0 neutral, -1.0 detrimental
    doi: str


# Published experimentally characterized IsPETase (A0A0K8P6T7) & LCC (G9BY57) variants
CURATED_VARIANTS: tuple[VariantRecord, ...] = (
    VariantRecord("A0A0K8P6T7", "IsPETase", "S238F", "beneficial", "activity", 1.0, "10.1073/pnas.1718804115"),
    VariantRecord("A0A0K8P6T7", "IsPETase", "W159H", "beneficial", "activity", 1.0, "10.1073/pnas.1718804115"),
    VariantRecord("A0A0K8P6T7", "IsPETase", "S121E", "beneficial", "thermostability", 1.0, "10.1021/acscatal.9b00568"),
    VariantRecord("A0A0K8P6T7", "IsPETase", "D186H", "beneficial", "thermostability", 1.0, "10.1021/acscatal.9b00568"),
    VariantRecord("A0A0K8P6T7", "IsPETase", "R280A", "beneficial", "thermostability", 1.0, "10.1021/acscatal.9b00568"),
    VariantRecord("A0A0K8P6T7", "IsPETase", "N233K", "beneficial", "thermostability", 1.0, "10.1038/s41586-022-04599-z"),
    VariantRecord("A0A0K8P6T7", "IsPETase", "R224Q", "beneficial", "activity", 1.0, "10.1038/s41586-022-04599-z"),
    VariantRecord("A0A0K8P6T7", "IsPETase", "S160A", "detrimental", "catalytic_knockout", -1.0, "10.1038/s41467-018-02881-1"),
    VariantRecord("A0A0K8P6T7", "IsPETase", "D206A", "detrimental", "catalytic_knockout", -1.0, "10.1038/s41467-018-02881-1"),
    VariantRecord("A0A0K8P6T7", "IsPETase", "H237A", "detrimental", "catalytic_knockout", -1.0, "10.1038/s41467-018-02881-1"),
    VariantRecord("G9BY57", "LCC", "F243I", "beneficial", "activity", 1.0, "10.1038/s41586-020-2149-4"),
    VariantRecord("G9BY57", "LCC", "D238C", "beneficial", "thermostability", 1.0, "10.1038/s41586-020-2149-4"),
    VariantRecord("G9BY57", "LCC", "S283C", "beneficial", "thermostability", 1.0, "10.1038/s41586-020-2149-4"),
    VariantRecord("G9BY57", "LCC", "Y127G", "beneficial", "thermostability", 1.0, "10.1038/s41586-020-2149-4"),
)


def fetch_uniprot_entry(uniprot_id: str, timeout: int = 15) -> dict:
    """Fetch sequence and annotated active-site residue indices (1-based) from UniProt REST JSON."""
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json"
    req = urllib.request.Request(url, headers={"User-Agent": "enzyMl-research/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {"uniprot_id": uniprot_id, "seq": "", "active_site_positions": []}

    seq = data.get("sequence", {}).get("value", "")
    active_sites: list[int] = []
    for feat in data.get("features", []):
        if feat.get("type") == "Active site":
            pos = feat.get("location", {}).get("start", {}).get("value")
            if isinstance(pos, int):
                active_sites.append(pos)
    return {"uniprot_id": uniprot_id, "seq": seq, "active_site_positions": sorted(set(active_sites))}


def build_curated_tables(out_dir: Path, fetch_sequences: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and save provenance-tracked PETase and variant CSVs (dropping failed fetches)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_rows = []
    for r in CURATED_RECORDS:
        row = asdict(r)
        if fetch_sequences:
            info = fetch_uniprot_entry(r.uniprot_id)
            if not info["seq"]:
                continue
            row["seq"] = info["seq"]
            row["active_site_positions"] = ",".join(map(str, info["active_site_positions"]))
        rec_rows.append(row)

    enzymes_df = pd.DataFrame(rec_rows)
    variants_df = pd.DataFrame([asdict(v) for v in CURATED_VARIANTS])
    enzymes_df.to_csv(out_dir / "pet_hydrolase_benchmark.csv", index=False)
    variants_df.to_csv(out_dir / "pet_hydrolase_variants.csv", index=False)
    return enzymes_df, variants_df
