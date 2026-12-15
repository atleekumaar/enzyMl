"""Unit tests for src/ecbench/metrics.py."""

import pandas as pd
from ecbench.metrics import compute_level_metrics, compute_majority_agreement


def test_compute_level_metrics_exact_and_missing():
    df = pd.DataFrame(
        {
            "id": ["P1", "P2", "P3"],
            "ec_number": ["1.1.1.1", "2.7.1.1,2.7.1.2", "3.4.21.4"],
            "m1": ["1.1.1.1", "2.7.1.1", "-"],
        }
    )
    m4 = compute_level_metrics(df, "m1", level=4, average="weighted")
    assert 0.0 < m4.f1 < 1.0
    assert abs(m4.coverage_pct - (2 / 3 * 100.0)) < 1e-6

    m1 = compute_level_metrics(df, "m1", level=1, average="weighted")
    assert m1.f1 >= m4.f1


def test_majority_agreement():
    df = pd.DataFrame(
        {
            "id": ["P1", "P2"],
            "ec_number": ["1.1.1.1", "2.7.1.1"],
            "m1": ["1.1.1.1", "2.7.1.1"],
            "m2": ["1.1.1.1", "3.1.1.1"],
            "m3": ["1.1.1.1", "-"],
        }
    )
    res = compute_majority_agreement(df)
    counts = dict(zip(res["model"], res["agreement_count"]))
    assert counts["m1"] == 1
    assert counts["m2"] == 1
    assert counts["m3"] == 1
