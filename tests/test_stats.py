"""Unit tests for src/ecbench/stats.py."""

import pandas as pd
from ecbench.stats import bootstrap_level_f1, mcnemar_exact_match


def test_bootstrap_and_mcnemar():
    df = pd.DataFrame(
        {
            "id": [f"P{i}" for i in range(10)],
            "ec_number": ["1.1.1.1"] * 5 + ["2.7.1.1"] * 5,
            "m1": ["1.1.1.1"] * 5 + ["2.7.1.1"] * 4 + ["3.1.1.1"],
            "m2": ["1.1.1.1"] * 3 + ["-"] * 2 + ["2.7.1.1"] * 2 + ["-"] * 3,
        }
    )
    ci = bootstrap_level_f1(df, "m1", level=4, n_boot=50, seed=42)
    assert 0.0 <= ci.ci_low <= ci.mean <= ci.ci_high <= 1.0

    mc = mcnemar_exact_match(df, "m1", "m2", level=4)
    assert mc["n10_a_only"] == 4
    assert mc["n01_b_only"] == 0
    assert mc["acc_a"] > mc["acc_b"]
