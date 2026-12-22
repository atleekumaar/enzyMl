"""Part 9 Scientific Evaluation: Ranking, Precision@K, Enrichment & Bootstrap Spearman CI."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def precision_at_k(y_true_binary: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Fraction of top-k scored items that are positive."""
    if len(y_true_binary) == 0 or k <= 0:
        return 0.0
    k_eff = min(k, len(y_true_binary))
    top_idx = np.argsort(-scores)[:k_eff]
    return float(np.mean(y_true_binary[top_idx]))


def recall_at_k(y_true_binary: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Fraction of all positives captured in the top-k scored items."""
    total_pos = int(np.sum(y_true_binary))
    if total_pos == 0 or k <= 0:
        return 0.0
    k_eff = min(k, len(y_true_binary))
    top_idx = np.argsort(-scores)[:k_eff]
    return float(np.sum(y_true_binary[top_idx]) / total_pos)


def enrichment_factor_at_k(y_true_binary: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Precision@k divided by base positive prevalence."""
    base_rate = float(np.mean(y_true_binary)) if len(y_true_binary) > 0 else 0.0
    if base_rate <= 0.0:
        return 0.0
    return precision_at_k(y_true_binary, scores, k) / base_rate


def bootstrap_spearman_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Spearman rho and 95% bootstrap confidence interval."""
    rho = float(spearmanr(y_true, scores).statistic)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(y_true[idx]) == 0 or np.std(scores[idx]) == 0:
            continue
        r = float(spearmanr(y_true[idx], scores[idx]).statistic)
        if np.isfinite(r):
            boots.append(r)
    if not boots:
        return {"rho": rho, "ci_low": float("nan"), "ci_high": float("nan")}
    return {
        "rho": rho,
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
    }
