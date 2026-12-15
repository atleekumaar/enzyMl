"""Structure-Conditioned Sequence Design & Catalytic-Site Preservation (Module D).

Provides active-site-fixed position masking (compatible with ProteinMPNN fixed_positions
and ESM-2/ESM-3) and plausibility filtering. Never claims a designed sequence is a
functional enzyme without wet-lab experimental validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class DesignCandidate:
    variant_id: str
    mutations: tuple[str, ...]
    plm_score: float
    mpnn_score: float
    catalytic_preserved: bool
    mean_pocket_plddt: float
    status: str = "computational_candidate_unvalidated"


def build_fixed_positions_mask(
    seq_len: int,
    catalytic_positions_1based: Sequence[int],
    immutable_positions_1based: Sequence[int] = (),
) -> list[int]:
    """Return sorted 1-based positions that must remain fixed during sequence design."""
    fixed = {p for p in catalytic_positions_1based if 1 <= p <= seq_len}
    fixed.update(p for p in immutable_positions_1based if 1 <= p <= seq_len)
    return sorted(fixed)


def select_pocket_design_positions(
    coords_ca: np.ndarray,
    catalytic_positions_1based: Sequence[int],
    min_dist_a: float = 4.0,
    max_dist_a: float = 12.0,
) -> list[int]:
    """Select non-catalytic 1-based positions within [min_dist_a, max_dist_a] of catalytic triad."""
    n = len(coords_ca)
    cat_idx = [p - 1 for p in catalytic_positions_1based if 1 <= p <= n]
    if not cat_idx:
        return []
    cat_set = set(catalytic_positions_1based)
    cat_coords = coords_ca[cat_idx]
    selected: list[int] = []
    for i in range(n):
        pos1 = i + 1
        if pos1 in cat_set:
            continue
        d = float(np.min(np.linalg.norm(cat_coords - coords_ca[i][None, :], axis=1)))
        if min_dist_a <= d <= max_dist_a:
            selected.append(pos1)
    return selected


def filter_design_candidate(
    candidate: DesignCandidate,
    min_plddt: float = 70.0,
    min_plm_score: float = -5.0,
) -> bool:
    """Apply conservative computational plausibility & catalytic preservation filters."""
    if not candidate.catalytic_preserved:
        return False
    if candidate.mean_pocket_plddt < min_plddt:
        return False
    if candidate.plm_score < min_plm_score:
        return False
    return True
