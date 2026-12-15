"""Calibrated Enzyme vs. Non-Enzyme binary gating (Research Gap C2).

Evaluates AUROC, AUPRC, Brier score, Expected Calibration Error (ECE),
and False Discovery Rate (FDR) to prevent closed-world false positives.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class GatingMetrics:
    auroc: float
    auprc: float
    brier: float
    ece: float
    fdr_at_threshold: float
    precision_at_threshold: float
    recall_at_threshold: float
    threshold: float


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


class CalibratedEnzymeGate:
    """Logistic enzyme/non-enzyme discriminator with temperature scaling."""

    def __init__(self, C: float = 1.0, max_iter: int = 1000, random_state: int = 42) -> None:
        self.clf = LogisticRegression(C=C, max_iter=max_iter, random_state=random_state, class_weight="balanced")
        self.temperature: float = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CalibratedEnzymeGate":
        self.clf.fit(X, y)
        return self

    def calibrate_temperature(self, X_val: np.ndarray, y_val: np.ndarray, grid: np.ndarray | None = None) -> float:
        """Fit scalar temperature T > 0 on validation logits by minimizing NLL."""
        logits = self.clf.decision_function(X_val)
        if grid is None:
            grid = np.linspace(0.25, 4.0, 76)
        best_t, best_nll = 1.0, float("inf")
        eps = 1e-12
        for t in grid:
            p = 1.0 / (1.0 + np.exp(-np.clip(logits / t, -30.0, 30.0)))
            p = np.clip(p, eps, 1.0 - eps)
            nll = -float(np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p)))
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)
        self.temperature = best_t
        return best_t

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.clf.decision_function(X) / self.temperature
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    def evaluate(self, X: np.ndarray, y_true: np.ndarray, threshold: float = 0.5) -> GatingMetrics:
        probs = self.predict_proba(X)
        preds = (probs >= threshold).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fdr = fp / (tp + fp) if (tp + fp) > 0 else 0.0
        return GatingMetrics(
            auroc=float(roc_auc_score(y_true, probs)),
            auprc=float(average_precision_score(y_true, probs)),
            brier=float(brier_score_loss(y_true, probs)),
            ece=compute_ece(y_true, probs),
            fdr_at_threshold=fdr,
            precision_at_threshold=prec,
            recall_at_threshold=rec,
            threshold=threshold,
        )
