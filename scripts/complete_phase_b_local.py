"""Compute Task 2 EC Completion coverage & agreement on bundled EC-Bench results."""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecbench.metrics import compute_majority_agreement  # noqa: E402

DATA_DIR = ROOT / "external" / "EC-Bench" / "data"
OUT_DIR = ROOT / "reports"


def main() -> None:
    rows = []
    for split in ("test_100", "test_30", "price149_100", "price149_30"):
        fname = (
            f"results_test_{split.split('_')[1]}_go_3.csv"
            if split.startswith("test_")
            else f"results_price_149_{split.split('_')[1]}_go_3.csv"
        )
        df = pd.read_csv(DATA_DIR / fname)
        agr = compute_majority_agreement(df)
        ignore = {"id", "ec_number", "species", "seq"}
        model_cols = [c for c in df.columns if c not in ignore]
        cov_map = {}
        for col in model_cols:
            # Complete 4-level EC prediction (no '-' wildcards)
            complete = df[col].astype(str).apply(
                lambda s: any(len(x.strip().split(".")) == 4 and "-" not in x for x in s.split(","))
            )
            cov_map[col] = float(complete.mean() * 100.0)
        agr["split"] = split
        agr["complete_ec_coverage_pct"] = agr["model"].map(cov_map).round(2)
        rows.append(agr)

    out_df = pd.concat(rows, ignore_index=True)
    out_df.to_csv(OUT_DIR / "phase_b_task2_completion_summary.csv", index=False)
    piv = out_df.pivot(index="model", columns="split", values="agreement_count")
    print("=== Task 2 Majority Agreement Counts ===")
    print(piv.to_string())


if __name__ == "__main__":
    main()
