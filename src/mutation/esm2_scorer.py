"""Mutation Effect Scoring & Catalytic-Site Constraint Gating (Module C).

Combines protein language model masked marginal log-likelihoods (ESM-2 PLL)
with Squidly/M-CSA catalytic residue preservation and local 3D pocket features.
Explicitly treats scores as computational prioritization, never experimental activity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
MUT_PATTERN = re.compile(r"^([A-Z])(\d+)([A-Z])$")


@dataclass(frozen=True)
class ParsedMutation:
    wt_aa: str
    pos_1based: int
    mut_aa: str


def parse_mutation(mut_str: str) -> ParsedMutation:
    """Parse standard single-point mutation string like 'S238F'."""
    m = MUT_PATTERN.match(mut_str.strip().upper())
    if not m:
        raise ValueError(f"Invalid single-point mutation string: {mut_str!r}")
    return ParsedMutation(wt_aa=m.group(1), pos_1based=int(m.group(2)), mut_aa=m.group(3))


def generate_single_substitutions(seq: str, positions_1based: Sequence[int]) -> list[str]:
    """Generate controlled single amino-acid substitutions at specified 1-based positions."""
    muts: list[str] = []
    for pos in positions_1based:
        if 1 <= pos <= len(seq):
            wt = seq[pos - 1]
            for aa in AMINO_ACIDS:
                if aa != wt:
                    muts.append(f"{wt}{pos}{aa}")
    return muts


def mechanistically_constrained_score(
    pll_delta: float,
    is_catalytic: bool,
    dist_to_catalytic_a: float,
    local_plddt: float,
    catalytic_penalty: float = -10.0,
    pocket_bonus_radius_a: float = 12.0,
) -> float:
    """Score a variant by gating direct catalytic-site knockouts and weighting pocket proximity.

    - Direct mutations at Squidly/annotated catalytic residues receive `catalytic_penalty`
      (abstention / hard constraint against active-site destruction).
    - Non-catalytic mutations within `pocket_bonus_radius_a` and high structural confidence
      (local_plddt >= 70) retain full/weighted pLM plausibility.
    """
    if is_catalytic:
        return catalytic_penalty
    plddt_weight = min(1.0, max(0.2, local_plddt / 100.0))
    if np.isfinite(dist_to_catalytic_a) and dist_to_catalytic_a <= pocket_bonus_radius_a:
        pocket_weight = 1.15
    else:
        pocket_weight = 1.0
    return float(pll_delta * plddt_weight * pocket_weight)


import numpy as np  # noqa: E402
