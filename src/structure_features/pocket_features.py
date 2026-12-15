"""Local 3D catalytic-pocket geometric descriptors (upgrading from global 14-D CA).

Extracts residue-level and triad-level 3D features from PDB / AlphaFold CA atoms:
- Minimum CA-CA distance from each residue to catalytic triad residues
- Local 8 A and 12 A packing density around each residue
- Catalytic triad pairwise distances & local pLDDT confidence
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ResiduePocketContext:
    res_idx_1based: int
    min_dist_to_triad: float
    neighbors_8a: int
    neighbors_12a: int
    plddt: float
    is_catalytic_triad: bool


def compute_triad_geometry(coords: np.ndarray, triad_indices_0based: list[int]) -> dict[str, float]:
    """Compute pairwise distances among catalytic triad CA atoms."""
    valid = [i for i in triad_indices_0based if 0 <= i < len(coords)]
    if len(valid) < 2:
        return {"triad_mean_dist": 0.0, "triad_max_dist": 0.0}
    pts = coords[valid]
    diff = pts[:, None, :] - pts[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1))
    triu = dmat[np.triu_indices(len(valid), k=1)]
    return {
        "triad_mean_dist": float(np.mean(triu)),
        "triad_max_dist": float(np.max(triu)),
    }


def extract_residue_pocket_context(
    coords: np.ndarray,
    plddt: np.ndarray,
    res_idx_1based: int,
    triad_indices_1based: list[int],
) -> ResiduePocketContext:
    """Compute local 3D pocket & triad-distance features for a 1-based residue index."""
    n = len(coords)
    idx0 = res_idx_1based - 1
    if not (0 <= idx0 < n):
        raise IndexError(f"Residue index {res_idx_1based} out of bounds for structure length {n}")

    triad_0 = [t - 1 for t in triad_indices_1based if 1 <= t <= n]
    pos = coords[idx0]
    dists = np.sqrt(np.sum((coords - pos) ** 2, axis=1))

    n8 = int(np.sum((dists < 8.0) & (np.arange(n) != idx0)))
    n12 = int(np.sum((dists < 12.0) & (np.arange(n) != idx0)))
    min_triad = float(np.min(dists[triad_0])) if triad_0 else float("inf")
    res_plddt = float(plddt[idx0]) if len(plddt) == n else 0.0

    return ResiduePocketContext(
        res_idx_1based=res_idx_1based,
        min_dist_to_triad=min_triad,
        neighbors_8a=n8,
        neighbors_12a=n12,
        plddt=res_plddt,
        is_catalytic_triad=(res_idx_1based in triad_indices_1based),
    )
