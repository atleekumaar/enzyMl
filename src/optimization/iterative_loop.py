"""Iterative AI Enzyme Optimization Loop (Module E).

Implements the 11-step modular optimization workflow:
parent analysis -> pocket position selection -> variant generation ->
plausibility + structural + catalytic checks -> uncertainty & multi-objective
ranking -> reproducible registry logging -> experimental feedback ingestion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence
import numpy as np
import pandas as pd

from design.mpnn_scoring import select_pocket_design_positions
from mutation.esm2_scorer import generate_single_substitutions, mechanistically_constrained_score, parse_mutation
from structure_features.pocket_geometry import compute_residue_pocket_features


@dataclass
class OptimizationCandidate:
    round_idx: int
    mutation: str
    plm_delta: float
    dist_to_cat_a: float
    local_plddt: float
    is_catalytic: bool
    uncertainty: float
    multi_obj_score: float
    prediction_source: str = "computational"
    measured_label: float | None = None


class IterativeEnzymeOptimizer:
    """Modular, feedback-aware variant prioritization loop."""

    def __init__(
        self,
        parent_id: str,
        parent_seq: str,
        target_substrate: str,
        catalytic_positions_1based: Sequence[int],
        coords_ca: np.ndarray,
        plddt: np.ndarray,
    ) -> None:
        self.parent_id = parent_id
        self.parent_seq = parent_seq
        self.target_substrate = target_substrate
        self.catalytic_positions = list(catalytic_positions_1based)
        self.coords_ca = coords_ca
        self.plddt = plddt
        self.history: list[OptimizationCandidate] = []
        self.experimental_feedback: dict[str, float] = {}

    def propose_positions(self, min_dist_a: float = 4.0, max_dist_a: float = 12.0) -> list[int]:
        """Identify non-catalytic pocket positions around the active site."""
        return select_pocket_design_positions(
            self.coords_ca, self.catalytic_positions, min_dist_a=min_dist_a, max_dist_a=max_dist_a
        )

    def run_round(
        self,
        round_idx: int,
        candidate_positions_1based: Sequence[int],
        pll_scores: Mapping[str, float],
        uncertainties: Mapping[str, float] | None = None,
        uncertainty_penalty: float = 0.5,
    ) -> pd.DataFrame:
        """Score, constrain, and rank variants for one optimization round."""
        muts = generate_single_substitutions(self.parent_seq, candidate_positions_1based)
        round_records: list[OptimizationCandidate] = []

        for mut in muts:
            if mut not in pll_scores:
                continue
            parsed = parse_mutation(mut)
            pf = compute_residue_pocket_features(
                self.coords_ca, self.plddt, self.catalytic_positions, parsed.pos_1based
            )
            base_score = mechanistically_constrained_score(
                pll_delta=float(pll_scores[mut]),
                is_catalytic=pf.is_catalytic,
                dist_to_catalytic_a=pf.dist_to_nearest_catalytic_a,
                local_plddt=pf.local_plddt,
            )
            unc = float(uncertainties.get(mut, 0.0)) if uncertainties else 0.0
            final_score = base_score - uncertainty_penalty * unc
            measured = self.experimental_feedback.get(mut)
            rec = OptimizationCandidate(
                round_idx=round_idx,
                mutation=mut,
                plm_delta=float(pll_scores[mut]),
                dist_to_cat_a=pf.dist_to_nearest_catalytic_a,
                local_plddt=pf.local_plddt,
                is_catalytic=pf.is_catalytic,
                uncertainty=unc,
                multi_obj_score=final_score,
                prediction_source="experimental+computational" if measured is not None else "computational",
                measured_label=measured,
            )
            round_records.append(rec)

        self.history.extend(round_records)
        df = pd.DataFrame([asdict(r) for r in round_records])
        if not df.empty:
            df = df.sort_values("multi_obj_score", ascending=False).reset_index(drop=True)
        return df

    def ingest_experimental_feedback(self, measured_outcomes: Mapping[str, float]) -> None:
        """Record wet-lab measured outcomes without overwriting computational predictions."""
        self.experimental_feedback.update({k: float(v) for k, v in measured_outcomes.items()})

    def save_registry(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "parent_id": self.parent_id,
            "target_substrate": self.target_substrate,
            "catalytic_positions": self.catalytic_positions,
            "n_experimental_feedback": len(self.experimental_feedback),
            "candidates": [asdict(r) for r in self.history],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
