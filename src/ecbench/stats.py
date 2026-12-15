"""Statistical rigor utilities for EC-Bench Step 1: Bootstrap CIs & McNemar tests."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from ecbench.metrics import _truncate_ec_set


@dataclass(frozen=True)
class BootstrapCI:
    model: str
    level: int
    mean: float
    ci_low: float
    ci_high: float
    n_boot: int


def bootstrap_level_f1(
    df: pd.DataFrame,
    pred_col: str,
    level: int,
    average: str = "weighted",
    target_col: str = "ec_number",
    n_boot: int = 1000,
    seed: int = 42,
) -> BootstrapCI:
    """Compute bootstrap 95% CI for EC-level F1 score."""
    pred_lists = [_truncate_ec_set(v, level) for v in df[pred_col]]
    true_lists = [_truncate_ec_set(v, level) for v in df[target_col]]
    all_classes = sorted({x for row in pred_lists + true_lists for x in row if x != "-"})

    mlb = MultiLabelBinarizer(classes=all_classes)
    mlb.fit([all_classes])
    y_pred = mlb.transform([[x for x in r if x != "-"] for r in pred_lists])
    y_true = mlb.transform([[x for x in r if x != "-"] for r in true_lists])

    rng = np.random.default_rng(seed)
    n = len(df)
    scores = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[b] = f1_score(y_true[idx], y_pred[idx], average=average, zero_division=0)

    return BootstrapCI(
        model=pred_col,
        level=level,
        mean=float(np.mean(scores)),
        ci_low=float(np.percentile(scores, 2.5)),
        ci_high=float(np.percentile(scores, 97.5)),
        n_boot=n_boot,
    )


def mcnemar_exact_match(
    df: pd.DataFrame,
    model_a: str,
    model_b: str,
    level: int = 4,
    target_col: str = "ec_number",
) -> dict[str, float | int]:
    """Compare two models via McNemar chi-square (with continuity correction) on per-protein exact set match."""
    a_ok = np.array(
        [_truncate_ec_set(a, level) == _truncate_ec_set(t, level) for a, t in zip(df[model_a], df[target_col])]
    )
    b_ok = np.array(
        [_truncate_ec_set(b, level) == _truncate_ec_set(t, level) for b, t in zip(df[model_b], df[target_col])]
    )
    n10 = int(np.sum(a_ok & ~b_ok))  # A right, B wrong
    n01 = int(np.sum(~a_ok & b_ok))  # A wrong, B right
    denom = n10 + n01
    chi2 = ((abs(n10 - n01) - 1) ** 2 / denom) if denom > 0 else 0.0
    return {
        "n10_a_only": n10,
        "n01_b_only": n01,
        "chi2_cc": float(chi2),
        "acc_a": float(np.mean(a_ok)),
        "acc_b": float(np.mean(b_ok)),
    }
