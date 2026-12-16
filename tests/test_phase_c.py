"""Unit tests for Phase C modules (C3 hierarchy & C6 substrate compatibility)."""

import numpy as np

from hierarchy.hierarchical_ec import enforce_hierarchical_consistency, parse_ec_hierarchy
from reaction_analysis.substrate_compatibility import CURATED_SUBSTRATES, combine_enzyme_substrate_features


def test_hierarchical_consistency():
    assert parse_ec_hierarchy("1.2.3.4") == ("1", "1.2", "1.2.3", "1.2.3.4")
    l1_p = np.array([[0.9, 0.1]])
    l2_p = np.array([[0.8, 0.2]])
    l3_p = np.array([[0.8, 0.2]])
    # Even if flat L4 slightly prefers 2.1.1.1 (0.55 vs 0.45), hierarchy prefers 1.1.1.1
    l4_p = np.array([[0.45, 0.55]])
    preds = enforce_hierarchical_consistency(
        l1_p, l2_p, l3_p, l4_p,
        ["1", "2"], ["1.1", "2.1"], ["1.1.1", "2.1.1"], ["1.1.1.1", "2.1.1.1"]
    )
    assert preds == ["1.1.1.1"]


def test_substrate_compatibility_features():
    assert len(CURATED_SUBSTRATES) == 5
    e = np.ones((3, 8), dtype=np.float32)
    s = np.ones((3, 16), dtype=np.float32)
    out = combine_enzyme_substrate_features(e, s)
    assert out.shape == (3, 24)
