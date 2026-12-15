"""Unit tests for Phase C-F extension modules."""

import numpy as np

from gating.enzyme_classifier import CalibratedEnzymeGate, compute_ece
from uncertainty.calibration import compute_risk_coverage, cosine_margin_uncertainty
from structure_features.contact_graph import FEATURE_DIM, extract_ca_features
from fusion.seq_struct_fusion import LinearProbeECClassifier, build_fused_features
from bioremediation.pet_hydrolase import has_gxsxg_nucleophilic_elbow


def test_gating_and_calibration():
    rng = np.random.default_rng(42)
    X_pos = rng.normal(1.0, 0.5, size=(60, 16))
    X_neg = rng.normal(-1.0, 0.5, size=(60, 16))
    X = np.vstack([X_pos, X_neg])
    y = np.array([1] * 60 + [0] * 60)

    gate = CalibratedEnzymeGate().fit(X[:80], y[:80])
    t = gate.calibrate_temperature(X[80:], y[80:])
    assert t > 0
    m = gate.evaluate(X, y)
    assert m.auroc > 0.9
    assert 0.0 <= m.ece <= 1.0
    assert compute_ece(np.array([1, 0]), np.array([0.9, 0.1])) < 0.2


def test_uncertainty_risk_coverage():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(10, 8))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    centroids = rng.normal(size=(5, 8))
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    idx, sim, margin = cosine_margin_uncertainty(emb, centroids)
    assert idx.shape == (10,)
    assert sim.shape == (10,)
    assert margin.shape == (10,)

    correct = np.array([1, 1, 1, 0, 1, 0, 0, 1, 1, 0])
    conf = np.linspace(0.1, 0.99, 10)
    rc = compute_risk_coverage(correct, conf)
    assert len(rc) == 5
    assert rc[0].coverage == 1.0


def test_structure_features_and_fusion():
    rng = np.random.default_rng(7)
    coords = np.cumsum(rng.normal(scale=3.8, size=(30, 3)), axis=0).astype(np.float32)
    plddt = np.full(30, 85.0, dtype=np.float32)
    feats = extract_ca_features(coords, plddt)
    assert feats.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(feats))

    seq_emb = rng.normal(size=(40, 12))
    struct_feat = rng.normal(size=(40, FEATURE_DIM))
    fused = build_fused_features(seq_emb, struct_feat, mode="fused")
    assert fused.shape == (40, 12 + FEATURE_DIM)

    y = np.array(["1.1.1.1"] * 20 + ["2.7.1.1"] * 20)
    clf = LinearProbeECClassifier().fit(fused, y)
    preds, conf = clf.predict_with_confidence(fused)
    assert len(preds) == 40
    assert np.all((conf >= 0.0) & (conf <= 1.0))


def test_pet_motif():
    assert has_gxsxg_nucleophilic_elbow("AAAGWSMGGGG")
    assert not has_gxsxg_nucleophilic_elbow("AAAAAAAAAAAA")
