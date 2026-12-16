"""Hierarchical Multi-Label EC Prediction & Tree-Consistency Utilities (Gap C3)."""

from __future__ import annotations

import numpy as np


def parse_ec_hierarchy(ec: str) -> tuple[str, str, str, str]:
    """Return (L1, L2, L3, L4) prefixes for a 4-level EC string."""
    parts = [p.strip() for p in ec.strip().split(".")]
    while len(parts) < 4:
        parts.append("-")
    return (
        parts[0],
        f"{parts[0]}.{parts[1]}",
        f"{parts[0]}.{parts[1]}.{parts[2]}",
        f"{parts[0]}.{parts[1]}.{parts[2]}.{parts[3]}",
    )


def enforce_hierarchical_consistency(
    l1_probs: np.ndarray,
    l2_probs: np.ndarray,
    l3_probs: np.ndarray,
    l4_probs: np.ndarray,
    l1_labels: list[str],
    l2_labels: list[str],
    l3_labels: list[str],
    l4_labels: list[str],
) -> list[str]:
    """Select L4 EC maximizing product of hierarchical path probabilities P(L1)*P(L2)*P(L3)*P(L4)."""
    l1_map = {lbl: i for i, lbl in enumerate(l1_labels)}
    l2_map = {lbl: i for i, lbl in enumerate(l2_labels)}
    l3_map = {lbl: i for i, lbl in enumerate(l3_labels)}

    # Precompute parent indices for each L4 class
    p1 = np.array([l1_map.get(parse_ec_hierarchy(ec)[0], -1) for ec in l4_labels])
    p2 = np.array([l2_map.get(parse_ec_hierarchy(ec)[1], -1) for ec in l4_labels])
    p3 = np.array([l3_map.get(parse_ec_hierarchy(ec)[2], -1) for ec in l4_labels])

    preds: list[str] = []
    for n in range(len(l4_probs)):
        s1 = np.where(p1 >= 0, l1_probs[n, np.maximum(p1, 0)], 1e-6)
        s2 = np.where(p2 >= 0, l2_probs[n, np.maximum(p2, 0)], 1e-6)
        s3 = np.where(p3 >= 0, l3_probs[n, np.maximum(p3, 0)], 1e-6)
        joint = np.log(s1.clip(1e-9)) + np.log(s2.clip(1e-9)) + np.log(s3.clip(1e-9)) + np.log(l4_probs[n].clip(1e-9))
        preds.append(l4_labels[int(np.argmax(joint))])
    return preds
