"""Uncertainty-aware EC prediction & selective abstention (Research Gap C4).

Separates model confidence (max similarity / margin / softmax entropy) from
out-of-distribution (OOD) distance and produces risk-coverage curves.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RiskCoveragePoint:
    confidence_threshold: float
    coverage: float
    selective_accuracy: float
    n_accepted: int


def cosine_margin_uncertainty(test_emb: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (top_idx, top_sim, margin) for normalized embeddings vs. class centroids."""
    sims = test_emb @ centroids.T
    part = np.partition(sims, -2, axis=1)
    top_idx = np.argmax(sims, axis=1)
    top_sim = part[:, -1]
    second_sim = part[:, -2]
    margin = top_sim - second_sim
    return top_idx, top_sim, margin


def compute_risk_coverage(
    is_correct: np.ndarray,
    confidence: np.ndarray,
    quantiles: np.ndarray | None = None,
) -> list[RiskCoveragePoint]:
    """Compute selective accuracy vs. coverage across confidence thresholds."""
    if quantiles is None:
        quantiles = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
    points: list[RiskCoveragePoint] = []
    n = len(is_correct)
    for q in quantiles:
        thr = float(np.quantile(confidence, q))
        mask = confidence >= thr
        n_acc = int(np.sum(mask))
        cov = n_acc / n if n > 0 else 0.0
        acc = float(np.mean(is_correct[mask])) if n_acc > 0 else 0.0
        points.append(
            RiskCoveragePoint(
                confidence_threshold=thr,
                coverage=cov,
                selective_accuracy=acc,
                n_accepted=n_acc,
            )
        )
    return points
