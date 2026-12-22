"""Unit tests for Part 9 multi-point EnzEngDB loader & ranking/enrichment metrics."""

from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

from mutation.enzengdb_loader import load_multi_point_variants, parse_mutation_list
from evaluation.ranking_metrics import (
    bootstrap_spearman_ci,
    enrichment_factor_at_k,
    precision_at_k,
    recall_at_k,
)


def test_multi_point_loader():
    assert parse_mutation_list("K2A,T3G", "MKTAA") == ["K2A", "T3G"]
    assert parse_mutation_list("X2A", "MKTAA") is None  # WT mismatch

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "enz.csv"
        pd.DataFrame(
            {
                "enzyme_name_from_paper": ["ScaffA", "ScaffA", "ScaffB"],
                "Uniprot_ID(if applicable)": ["U1", "U1", "U2"],
                "parent_aa": ["MKTAA", "MKTAA", "GGGG"],
                "aminoacid_mutations_from_parent": ["K2A", "K2A,T3G", "G2A"],
                "TTN (if applicable)": [120.0, 200.0, np.nan],
                "activity_for_reaction_% (if applicable)": [np.nan, np.nan, 45.0],
                "doi": ["10.1/a", "10.1/a", "10.1/b"],
            }
        ).to_csv(p, index=False)

        df = load_multi_point_variants(p)
        assert len(df) == 3
        assert df.iloc[1]["n_mutations"] == 2
        assert df.iloc[2]["metric_type"] == "activity_pct"


def test_ranking_metrics():
    y_bin = np.array([1, 1, 0, 0, 0, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    assert abs(precision_at_k(y_bin, scores, 2) - 1.0) < 1e-6
    assert abs(recall_at_k(y_bin, scores, 2) - (2.0 / 3.0)) < 1e-6
    assert enrichment_factor_at_k(y_bin, scores, 2) > 2.0

    y_cont = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    s_cont = np.array([1.1, 1.9, 3.2, 3.8, 5.1, 6.2])
    ci = bootstrap_spearman_ci(y_cont, s_cont, n_boot=100, seed=42)
    assert ci["rho"] > 0.9
    assert ci["ci_low"] <= ci["rho"] <= ci["ci_high"]
