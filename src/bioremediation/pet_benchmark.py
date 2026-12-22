"""Cross-family & Sequence-vs-Structure evaluation for PET hydrolases (Part 4 / Module A).

Separates positive, negative, and unknown evidence (never treating 'unknown' as
confirmed negative), and evaluates generalization across enzyme families.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class FamilyHoldoutResult:
    held_out_family: str
    feature_mode: str
    n_test: int
    n_pos: int
    n_neg: int
    auroc: float
    auprc: float
    brier: float


def filter_labeled_evidence(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only confirmed positive and negative records; exclude 'unknown' from supervised labels."""
    return df[df["evidence_label"].isin(["positive", "negative"])].reset_index(drop=True)


def evaluate_cross_family_holdout(
    df: pd.DataFrame,
    X_seq: np.ndarray,
    X_struct: np.ndarray,
    held_out_positive_family: str,
    random_state: int = 42,
) -> list[FamilyHoldoutResult]:
    """Train on all non-held-out positive families + negatives; test on held-out family + all negatives."""
    if len(df) != len(X_seq) or len(df) != len(X_struct):
        raise ValueError("Feature arrays must match DataFrame length")

    y = (df["evidence_label"] == "positive").astype(int).to_numpy()
    is_held_pos = (df["family"] == held_out_positive_family) & (y == 1)
    is_other_pos = (df["family"] != held_out_positive_family) & (y == 1)
    is_neg = y == 0

    train_mask = (is_other_pos | is_neg).to_numpy()
    test_mask = (is_held_pos | is_neg).to_numpy()

    if not np.any(is_held_pos) or not np.any(is_other_pos) or not np.any(is_neg):
        raise ValueError(f"Insufficient positives/negatives for held-out family {held_out_positive_family!r}")

    s_norm = X_seq / np.linalg.norm(X_seq, axis=1, keepdims=True).clip(min=1e-9)
    t_norm = X_struct / np.linalg.norm(X_struct, axis=1, keepdims=True).clip(min=1e-9)
    modes = {
        "sequence": s_norm,
        "structure": t_norm,
        "fused": np.hstack([s_norm, t_norm]),
    }

    results: list[FamilyHoldoutResult] = []
    for mode_name, X in modes.items():
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_mask])
        X_te = scaler.transform(X[test_mask])

        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=random_state)
        clf.fit(X_tr, y[train_mask])
        probs = clf.predict_proba(X_te)[:, 1]
        y_te = y[test_mask]

        results.append(
            FamilyHoldoutResult(
                held_out_family=held_out_positive_family,
                feature_mode=mode_name,
                n_test=int(len(y_te)),
                n_pos=int(np.sum(y_te == 1)),
                n_neg=int(np.sum(y_te == 0)),
                auroc=float(roc_auc_score(y_te, probs)),
                auprc=float(average_precision_score(y_te, probs)),
                brier=float(brier_score_loss(y_te, probs)),
            )
        )
    return results
