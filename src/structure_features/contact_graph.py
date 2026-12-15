"""Lightweight 3D structure feature extraction from AlphaFold / PDB files (C5).

Extracts fixed-dimensional geometric and confidence descriptors from CA atoms:
- Radius of gyration (normalized by N^(1/3))
- Contact density at 8 A and 12 A (excluding |i-j| < 6)
- Long-range contact fraction (|i-j| >= 24)
- Pairwise CA distance histogram (8 bins over 0..40 A)
- Mean & fraction high-confidence (pLDDT >= 70) from PDB B-factor column
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

FEATURE_DIM = 14


def parse_pdb_ca(pdb_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse CA coordinates (N, 3) and B-factors/pLDDT (N,) from a PDB file."""
    coords: list[list[float]] = []
    bfactors: list[float] = []
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                b = float(line[60:66]) if len(line) >= 66 and line[60:66].strip() else 0.0
                coords.append([x, y, z])
                bfactors.append(b)
    if not coords:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.asarray(coords, dtype=np.float32), np.asarray(bfactors, dtype=np.float32)


def extract_ca_features(coords: np.ndarray, plddt: np.ndarray | None = None) -> np.ndarray:
    """Compute a 14-D structural descriptor vector from CA coordinates."""
    n = len(coords)
    if n < 6:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    centroid = np.mean(coords, axis=0, keepdims=True)
    rg = float(np.sqrt(np.mean(np.sum((coords - centroid) ** 2, axis=1))))
    rg_norm = rg / (n ** (1.0 / 3.0))

    # Pairwise distances
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))

    idx = np.arange(n)
    sep = np.abs(idx[:, None] - idx[None, :])
    non_local = sep >= 6
    long_range = sep >= 24

    c8 = float(np.sum((dist < 8.0) & non_local)) / n
    c12 = float(np.sum((dist < 12.0) & non_local)) / n
    lr_ratio = float(np.sum((dist < 12.0) & long_range)) / max(1, int(np.sum((dist < 12.0) & non_local)))

    triu_d = dist[np.triu_indices(n, k=6)]
    hist, _ = np.histogram(triu_d, bins=np.linspace(0.0, 40.0, 9), density=False)
    hist_norm = hist.astype(np.float32) / max(1, len(triu_d))

    if plddt is not None and len(plddt) == n:
        mean_plddt = float(np.mean(plddt)) / 100.0
        frac_conf = float(np.mean(plddt >= 70.0))
    else:
        mean_plddt = 0.0
        frac_conf = 0.0

    feats = np.concatenate(
        [
            np.array([rg_norm, c8, c12, lr_ratio, mean_plddt, frac_conf], dtype=np.float32),
            hist_norm,
        ]
    )
    return feats
