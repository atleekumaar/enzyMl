"""Local 3D Catalytic Pocket & Active-Site Geometry Features (Module B).

Complements global contact_graph.py by computing residue-level distance to
predicted/annotated catalytic residues, local packing density, and local pLDDT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class PocketResidueFeatures:
    pos_1based: int
    dist_to_nearest_catalytic_a: float
    local_neighbors_8a: int
    local_neighbors_12a: int
    local_plddt: float
    is_catalytic: bool


def compute_residue_pocket_features(
    coords_ca: np.ndarray,
    plddt: np.ndarray,
    catalytic_positions_1based: Sequence[int],
    pos_1based: int,
) -> PocketResidueFeatures:
    """Compute local 3D pocket features for a single 1-based residue index."""
    n = len(coords_ca)
    if n == 0 or pos_1based < 1 or pos_1based > n:
        raise ValueError(f"Invalid residue position {pos_1based} for length {n}")

    idx0 = pos_1based - 1
    target_xyz = coords_ca[idx0]
    dists = np.linalg.norm(coords_ca - target_xyz[None, :], axis=1)

    valid_cat = [p - 1 for p in catalytic_positions_1based if 1 <= p <= n]
    if valid_cat:
        min_cat_dist = float(np.min(dists[valid_cat]))
    else:
        min_cat_dist = float("nan")

    # Exclude self (dist == 0)
    mask_other = np.arange(n) != idx0
    n8 = int(np.sum((dists < 8.0) & mask_other))
    n12 = int(np.sum((dists < 12.0) & mask_other))
    res_plddt = float(plddt[idx0]) if len(plddt) == n else 0.0

    return PocketResidueFeatures(
        pos_1based=pos_1based,
        dist_to_nearest_catalytic_a=min_cat_dist,
        local_neighbors_8a=n8,
        local_neighbors_12a=n12,
        local_plddt=res_plddt,
        is_catalytic=(pos_1based in set(catalytic_positions_1based)),
    )


def catalytic_triad_geometry(coords_ca: np.ndarray, catalytic_positions_1based: Sequence[int]) -> dict[str, float]:
    """Compute summary CA-CA distances among annotated/predicted catalytic residues."""
    n = len(coords_ca)
    valid = [p - 1 for p in catalytic_positions_1based if 1 <= p <= n]
    if len(valid) < 2:
        return {"mean_cat_dist_a": float("nan"), "max_cat_dist_a": float("nan")}

    sub = coords_ca[valid]
    diff = sub[:, None, :] - sub[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1))
    triu = dmat[np.triu_indices(len(valid), k=1)]
    return {"mean_cat_dist_a": float(np.mean(triu)), "max_cat_dist_a": float(np.max(triu))}
