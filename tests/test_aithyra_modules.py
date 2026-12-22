"""Unit tests for AITHYRA-aligned modules (Modules A, B, C) & preprocessing."""

import numpy as np
import pandas as pd

from ecbench.preprocessing import verify_zero_overlap
from bioremediation.dataset import CURATED_RECORDS, CURATED_VARIANTS
from bioremediation.pet_benchmark import evaluate_cross_family_holdout, filter_labeled_evidence
from structure_features.pocket_geometry import catalytic_triad_geometry, compute_residue_pocket_features
from mutation.esm2_scorer import (
    generate_single_substitutions,
    mechanistically_constrained_score,
    parse_mutation,
)


def test_preprocessing_overlap():
    tr = pd.DataFrame({"id": ["A", "B"], "seq": ["MKT", "GGG"]})
    ev = pd.DataFrame({"id": ["C", "B"], "seq": ["AAA", "MKT"]})
    ov = verify_zero_overlap(tr, ev)
    assert ov["id_overlap"] == 1
    assert ov["seq_overlap"] == 1


def test_curated_provenance():
    pos = [r for r in CURATED_RECORDS if r.evidence_label == "positive"]
    neg = [r for r in CURATED_RECORDS if r.evidence_label == "negative"]
    unk = [r for r in CURATED_RECORDS if r.evidence_label == "unknown"]
    assert len(pos) >= 8
    assert len(neg) >= 5
    assert len(unk) >= 2
    assert all(r.doi for r in CURATED_RECORDS)
    assert len(CURATED_VARIANTS) >= 14


def test_cross_family_holdout_excludes_unknown():
    df = pd.DataFrame(
        {
            "uniprot_id": ["P1", "P2", "P3", "N1", "N2", "U1"],
            "evidence_label": ["positive", "positive", "positive", "negative", "negative", "unknown"],
            "family": ["FamA", "FamA", "FamB", "Ctrl", "Ctrl", "Unk"],
        }
    )
    labeled = filter_labeled_evidence(df)
    assert len(labeled) == 5
    rng = np.random.default_rng(42)
    X_seq = rng.normal(size=(5, 8))
    X_struct = rng.normal(size=(5, 6))
    res = evaluate_cross_family_holdout(labeled, X_seq, X_struct, held_out_positive_family="FamB")
    assert len(res) == 3
    assert {r.feature_mode for r in res} == {"sequence", "structure", "fused"}


def test_pocket_geometry_and_mutation_gating():
    coords = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 0.0, 0.0], [15.0, 0.0, 0.0]], dtype=np.float32)
    plddt = np.array([95.0, 92.0, 90.0, 88.0], dtype=np.float32)
    triad = catalytic_triad_geometry(coords, [1, 3])
    assert abs(triad["mean_cat_dist_a"] - 7.6) < 1e-4

    pf = compute_residue_pocket_features(coords, plddt, [1, 3], pos_1based=2)
    assert not pf.is_catalytic
    assert abs(pf.dist_to_nearest_catalytic_a - 3.8) < 1e-4

    m = parse_mutation("S238F")
    assert (m.wt_aa, m.pos_1based, m.mut_aa) == ("S", 238, "F")
    subs = generate_single_substitutions("ACDE", [2])
    assert len(subs) == 19
    assert all(s.startswith("C2") for s in subs)

    s_cat = mechanistically_constrained_score(0.5, is_catalytic=True, dist_to_catalytic_a=0.0, local_plddt=95.0)
    s_ok = mechanistically_constrained_score(0.5, is_catalytic=False, dist_to_catalytic_a=6.0, local_plddt=95.0)
    assert s_cat < s_ok
