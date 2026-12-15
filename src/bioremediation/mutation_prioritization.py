"""Mechanistically Constrained Mutation Prioritization (AITHYRA / Ariane Mora alignment).

Combines:
1. Catalytic-site preservation gate (penalizes/abstains on catalytic triad / GxSxG hits)
2. Local 3D pocket distance & packing context
3. Sequence/structure log-likelihood scores (e.g., ESM-2 masked marginal PLL)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
import numpy as np
from scipy.stats import spearmanr

from structure_features.pocket_features import ResiduePocketContext


@dataclass(frozen=True)
class VariantScore:
    variant_id: str
    raw_pll: float
    constrained_score: float
    abstained: bool
    reason: str


_MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def parse_mutation_token(token: str) -> tuple[str, int, str]:
    """Parse a single point mutation like 'S160A' -> ('S', 160, 'A')."""
    m = _MUT_RE.match(token.strip().upper())
    if not m:
        raise ValueError(f"Invalid mutation token: {token!r}")
    return m.group(1), int(m.group(2)), m.group(3)


def score_variant_constrained(
    variant_id: str,
    mutation_tokens: list[str],
    raw_pll: float,
    pocket_contexts: dict[int, ResiduePocketContext],
    gxsxg_positions_1based: set[int] | None = None,
    triad_penalty: float = 10.0,
    shell_bonus_range: tuple[float, float] = (5.0, 15.0),
    shell_bonus: float = 0.5,
) -> VariantScore:
    """Apply mechanistic catalytic-site & 3D pocket constraints to raw pLM PLL."""
    gxsxg_positions_1based = gxsxg_positions_1based or set()
    abstained = False
    reasons: list[str] = []
    score = float(raw_pll)

    for tok in mutation_tokens:
        _, pos, _ = parse_mutation_token(tok)
        ctx = pocket_contexts.get(pos)
        if pos in gxsxg_positions_1based or (ctx is not None and ctx.is_catalytic_triad):
            abstained = True
            score -= triad_penalty
            reasons.append(f"hits_catalytic_site@{pos}")
        elif ctx is not None:
            lo, hi = shell_bonus_range
            if lo <= ctx.min_dist_to_triad <= hi and ctx.plddt >= 70.0:
                score += shell_bonus
                reasons.append(f"second_shell_pocket@{pos}")

    return VariantScore(
        variant_id=variant_id,
        raw_pll=float(raw_pll),
        constrained_score=score,
        abstained=abstained,
        reason=";".join(reasons) if reasons else "unconstrained_scaffold",
    )


def evaluate_variant_ranking(
    y_true_effect: np.ndarray,
    scores: np.ndarray,
    top_k: int = 5,
) -> dict[str, float]:
    """Compute Spearman rho and Precision@K for beneficial variants (y_true_effect > 0)."""
    rho, pval = spearmanr(y_true_effect, scores)
    order = np.argsort(-scores)[: min(top_k, len(scores))]
    prec_at_k = float(np.mean(y_true_effect[order] > 0)) if len(order) > 0 else 0.0
    return {
        "spearman_rho": float(0.0 if np.isnan(rho) else rho),
        "spearman_pval": float(1.0 if np.isnan(pval) else pval),
        f"precision_at_{top_k}": prec_at_k,
    }
