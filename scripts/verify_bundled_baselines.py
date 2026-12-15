"""Re-verify EC-Bench reported metrics from bundled results_*.csv files."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecbench.metrics import compute_majority_agreement, evaluate_results_table  # noqa: E402

DATA_DIR = ROOT / "external" / "EC-Bench" / "data"
OUT_DIR = ROOT / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "test_100": DATA_DIR / "results_test_100_go_3.csv",
    "test_30": DATA_DIR / "results_test_30_go_3.csv",
    "price149_100": DATA_DIR / "results_price_149_100_go_3.csv",
    "price149_30": DATA_DIR / "results_price_149_30_go_3.csv",
}


def main() -> None:
    t0 = time.perf_counter()
    all_frames: list[pd.DataFrame] = []
    agreement_frames: list[pd.DataFrame] = []

    for split_name, csv_path in DATASETS.items():
        df = pd.read_csv(csv_path)
        for avg in ("weighted", "macro"):
            res = evaluate_results_table(df, levels=(1, 2, 3, 4), average=avg)
            res.insert(0, "split", split_name)
            res.insert(1, "n_samples", len(df))
            all_frames.append(res)

        agr = compute_majority_agreement(df)
        agr.insert(0, "split", split_name)
        agreement_frames.append(agr)

    metrics_df = pd.concat(all_frames, ignore_index=True)
    agreement_df = pd.concat(agreement_frames, ignore_index=True)

    metrics_df.to_csv(OUT_DIR / "bundled_baseline_metrics.csv", index=False)
    agreement_df.to_csv(OUT_DIR / "bundled_baseline_agreement.csv", index=False)

    # Save Level-4 weighted F1 pivot summary for quick inspection
    lvl4_w = metrics_df[(metrics_df["level"] == 4) & (metrics_df["average"] == "weighted")]
    pivot = lvl4_w.pivot(index="model", columns="split", values="f1").round(4)
    pivot.to_csv(OUT_DIR / "bundled_level4_weighted_f1_summary.csv")

    elapsed = time.perf_counter() - t0
    git_commit = subprocess.check_output(
        ["git", "-C", str(ROOT / "external" / "EC-Bench"), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    meta = {
        "script": "scripts/verify_bundled_baselines.py",
        "ec_bench_commit": git_commit,
        "python": platform.python_version(),
        "os": platform.platform(),
        "runtime_sec": round(elapsed, 3),
        "datasets": {k: str(v.relative_to(ROOT)) for k, v in DATASETS.items()},
    }
    (OUT_DIR / "verify_bundled_baselines_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    print("=== Level-4 Weighted F1 Summary ===")
    print(pivot.to_string())
    print(f"\nCompleted in {elapsed:.2f}s. Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
