"""Step 1 Statistical Audit: 1000-resample Bootstrap 95% CIs & McNemar tests on EC-Bench."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecbench.stats import bootstrap_level_f1, mcnemar_exact_match  # noqa: E402

DATA_DIR = ROOT / "external" / "EC-Bench" / "data"
OUT_DIR = ROOT / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "test_100": DATA_DIR / "results_test_100_go_3.csv",
    "test_30": DATA_DIR / "results_test_30_go_3.csv",
    "price149_100": DATA_DIR / "results_price_149_100_go_3.csv",
    "price149_30": DATA_DIR / "results_price_149_30_go_3.csv",
}


def main() -> None:
    t0 = time.perf_counter()
    ci_rows = []
    mc_rows = []
    ignore = {"id", "ec_number", "species", "seq"}

    for split_name, path in SPLITS.items():
        df = pd.read_csv(path)
        models = [c for c in df.columns if c not in ignore]
        for m in models:
            ci = bootstrap_level_f1(df, m, level=4, average="weighted", n_boot=1000, seed=42)
            ci_rows.append(
                {
                    "split": split_name,
                    "model": m,
                    "level": 4,
                    "mean_f1": round(ci.mean, 4),
                    "ci_95_low": round(ci.ci_low, 4),
                    "ci_95_high": round(ci.ci_high, 4),
                }
            )
            if m != "blastp":
                mc = mcnemar_exact_match(df, m, "blastp", level=4)
                mc_rows.append({"split": split_name, "model": m, "ref": "blastp", **mc})

    ci_df = pd.DataFrame(ci_rows)
    mc_df = pd.DataFrame(mc_rows)
    ci_df.to_csv(OUT_DIR / "step1_bootstrap_ci_level4.csv", index=False)
    mc_df.to_csv(OUT_DIR / "step1_mcnemar_vs_blastp.csv", index=False)

    print("=== Step 1: Level-4 Weighted F1 with 95% Bootstrap CIs (test_30 & price149_30) ===")
    sub = ci_df[ci_df["split"].isin(["test_30", "price149_30"])].copy()
    sub["formatted"] = sub.apply(lambda r: f"{r['mean_f1']:.4f} [{r['ci_95_low']:.4f}, {r['ci_95_high']:.4f}]", axis=1)
    print(sub.pivot(index="model", columns="split", values="formatted").to_string())
    print(f"\nCompleted in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
