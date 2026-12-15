"""Curate provenance-tracked PETase & variant benchmark CSVs from UniProt REST API."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bioremediation.dataset import build_curated_tables  # noqa: E402


def main() -> None:
    out_dir = ROOT / "data"
    enzymes_df, variants_df = build_curated_tables(out_dir, fetch_sequences=True)
    print(f"Saved {len(enzymes_df)} enzyme records to {out_dir / 'pet_hydrolase_benchmark.csv'}")
    print(enzymes_df[["uniprot_id", "name", "evidence_label", "active_site_positions"]].to_string(index=False))
    print(f"\nSaved {len(variants_df)} variant records to {out_dir / 'pet_hydrolase_variants.csv'}")


if __name__ == "__main__":
    main()
