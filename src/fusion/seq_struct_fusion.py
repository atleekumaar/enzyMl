"""Sequence-only, Structure-only, and Sequence+Structure Fusion baselines (C5)."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def build_fused_features(
    seq_emb: np.ndarray,
    struct_feat: np.ndarray,
    mode: str = "fused",
) -> np.ndarray:
    """Return L2-normalized sequence, structure, or concatenated fused features."""
    if mode == "sequence":
        X = seq_emb
    elif mode == "structure":
        X = struct_feat
    elif mode == "fused":
        s_norm = seq_emb / np.linalg.norm(seq_emb, axis=1, keepdims=True).clip(min=1e-9)
        t_norm = struct_feat / np.linalg.norm(struct_feat, axis=1, keepdims=True).clip(min=1e-9)
        X = np.hstack([s_norm, t_norm])
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return X


class LinearProbeECClassifier:
    """Lightweight multinomial/OVA probe for comparing sequence vs. structure vs. fusion."""

    def __init__(self, C: float = 2.0, max_iter: int = 500, random_state: int = 42) -> None:
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, max_iter=max_iter, random_state=random_state)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearProbeECClassifier":
        Xs = self.scaler.fit_transform(X)
        self.clf.fit(Xs, y)
        return self

    def predict_with_confidence(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xs = self.scaler.transform(X)
        probs = self.clf.predict_proba(Xs)
        best_idx = np.argmax(probs, axis=1)
        preds = self.clf.classes_[best_idx]
        conf = probs[np.arange(len(probs)), best_idx]
        return preds, conf
