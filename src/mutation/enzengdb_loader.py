"""Enzyme Engineering Database (EnzEngDB V6) Loader & Split Hygiene (Module C).

Parses fhalab/EnzymeEngineeringDB protein-evolution-database_V6.csv with
strict provenance (DOI, reaction SMILES, enzyme scaffold) and supports
scaffold-level holdouts to prevent variant data leakage.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path
import pandas as pd

ENZENGDB_V6_URL = (
    "https://raw.githubusercontent.com/fhalab/EnzymeEngineeringDB/main/data/protein-evolution-database_V6.csv"
)
SINGLE_MUT_RE = re.compile(r"^[A-Z]\d+[A-Z]$")


def download_enzengdb_v6(out_path: Path, force: bool = False) -> Path:
    """Download EnzEngDB V6 CSV if not already cached."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.exists() or force:
        req = urllib.request.Request(ENZENGDB_V6_URL, headers={"User-Agent": "enzyMl-research/0.1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            out_path.write_bytes(resp.read())
    return out_path


def load_single_point_variants(csv_path: Path, max_rows: int | None = None) -> pd.DataFrame:
    """Extract clean single-point amino-acid variants with measured TTN or % activity."""
    df = pd.read_csv(csv_path, low_memory=False)
    rows: list[dict[str, object]] = []

    for _, r in df.iterrows():
        mut = str(r.get("aminoacid_mutations_from_parent", "")).strip()
        if not SINGLE_MUT_RE.match(mut):
            continue
        parent_seq = str(r.get("parent_aa", "") or r.get("parent_aminoacid_sequence", "")).replace(" ", "").strip()
        if not parent_seq or parent_seq == "nan":
            continue

        ttn = pd.to_numeric(r.get("TTN (if applicable)"), errors="coerce")
        act = pd.to_numeric(r.get("activity_for_reaction_% (if applicable)"), errors="coerce")
        if pd.isna(ttn) and pd.isna(act):
            continue

        rows.append(
            {
                "scaffold": str(r.get("enzyme_name_from_paper", "unknown")).strip(),
                "uniprot_id": str(r.get("Uniprot_ID(if applicable)", "")).strip(),
                "parent_seq": parent_seq,
                "mutation": mut,
                "ttn": float(ttn) if pd.notna(ttn) else float("nan"),
                "activity_pct": float(act) if pd.notna(act) else float("nan"),
                "reaction_smiles": str(r.get("reaction_smiles", "")).strip(),
                "doi": str(r.get("doi", "")).strip(),
            }
        )
        if max_rows is not None and len(rows) >= max_rows:
            break

    return pd.DataFrame(rows)


def parse_mutation_list(mut_str: str, parent_seq: str) -> list[str] | None:
    """Parse comma/slash/space-separated mutations and verify WT residues match `parent_seq`."""
    raw = str(mut_str).strip()
    if not raw or raw in ("nan", "None", "WT", "-"):
        return None
    tokens = [t.strip() for t in re.split(r"[,/;\s]+", raw) if t.strip()]
    if not tokens:
        return None
    for tok in tokens:
        m = re.match(r"^([A-Z])(\d+)([A-Z])$", tok)
        if not m:
            return None
        wt, pos = m.group(1), int(m.group(2))
        if pos < 1 or pos > len(parent_seq) or parent_seq[pos - 1] != wt:
            return None
    return tokens


def load_multi_point_variants(csv_path: Path, max_rows: int | None = None) -> pd.DataFrame:
    """Extract clean single- and multi-point variants with verified WT positions & measured labels."""
    df = pd.read_csv(csv_path, low_memory=False)
    rows: list[dict[str, object]] = []

    for _, r in df.iterrows():
        parent_seq = str(r.get("parent_aa", "") or r.get("parent_aminoacid_sequence", "")).replace(" ", "").strip()
        if not parent_seq or parent_seq == "nan":
            continue
        muts = parse_mutation_list(str(r.get("aminoacid_mutations_from_parent", "")), parent_seq)
        if not muts:
            continue

        ttn = pd.to_numeric(r.get("TTN (if applicable)"), errors="coerce")
        act = pd.to_numeric(r.get("activity_for_reaction_% (if applicable)"), errors="coerce")
        if pd.isna(ttn) and pd.isna(act):
            continue

        rows.append(
            {
                "scaffold": str(r.get("enzyme_name_from_paper", "unknown")).strip(),
                "uniprot_id": str(r.get("Uniprot_ID(if applicable)", "")).strip(),
                "parent_seq": parent_seq,
                "mutations": ",".join(muts),
                "n_mutations": len(muts),
                "ttn": float(ttn) if pd.notna(ttn) else float("nan"),
                "activity_pct": float(act) if pd.notna(act) else float("nan"),
                "metric_value": float(ttn) if pd.notna(ttn) else float(act),
                "metric_type": "ttn" if pd.notna(ttn) else "activity_pct",
                "doi": str(r.get("doi", "")).strip(),
            }
        )
        if max_rows is not None and len(rows) >= max_rows:
            break

    return pd.DataFrame(rows)


def scaffold_holdout_split(df: pd.DataFrame, test_scaffolds: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split variants by parent enzyme scaffold to prevent homologous variant leakage."""
    is_test = df["scaffold"].isin(test_scaffolds)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
