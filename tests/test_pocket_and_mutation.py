"""Unit tests for local 3D pocket features and mechanistically constrained mutation scoring."""

import numpy as np

from structure_features.pocket_features import compute_triad_geometry, extract_residue_pocket_context
from bioremediation.mutation_prioritization import (
    evaluate_variant_ranking,
    parse_mutation_token,
    score_variant_constrained,
)


def test_pocket_context_and_triad():
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [11.4, 0.0, 0.0],
            [15.2, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    plddt = np.array([92.0, 90.0, 88.0, 85.0, 80.0], dtype=np.float32)
    triad_geom = compute_triad_geometry(coords, [0, 2])
    assert abs(triad_geom["triad_mean_dist"] - 7.6) < 1e-4

    ctx_triad = extract_residue_pocket_context(coords, plddt, res_idx_1based=1, triad_indices_1based=[1, 3])
    assert ctx_triad.is_catalytic_triad is True
    assert ctx_triad.min_dist_to_triad == 0.0

    ctx_shell = extract_residue_pocket_context(coords, plddt, res_idx_1based=4, triad_indices_1based=[1, 3])
    assert ctx_shell.is_catalytic_triad is False
    assert abs(ctx_shell.min_dist_to_triad - 3.8) < 1e-4


def test_mutation_prioritization_abstains_on_triad():
    assert parse_mutation_token("S160A") == ("S", 160, "A")
    coords = np.zeros((250, 3), dtype=np.float32)
    coords[159] = [0.0, 0.0, 0.0]
    coords[205] = [6.0, 0.0, 0.0]
    coords[236] = [5.0, 4.0, 0.0]
    coords[120] = [14.0, 0.0, 0.0]  # 8 A from nearest triad residue (second shell)
    plddt = np.full(250, 90.0, dtype=np.float32)

    contexts = {
        160: extract_residue_pocket_context(coords, plddt, 160, [160, 206, 237]),
        121: extract_residue_pocket_context(coords, plddt, 121, [160, 206, 237]),
    }

    ko = score_variant_constrained("S160A", ["S160A"], raw_pll=-1.2, pocket_contexts=contexts, gxsxg_positions_1based={158, 159, 160, 161, 162})
    assert ko.abstained is True
    assert ko.constrained_score < ko.raw_pll

    ben = score_variant_constrained("S121E", ["S121E"], raw_pll=-1.2, pocket_contexts=contexts)
    assert ben.abstained is False
    assert ben.constrained_score > ben.raw_pll

    metrics = evaluate_variant_ranking(np.array([1.0, -1.0, 0.0]), np.array([ben.constrained_score, ko.constrained_score, -1.2]), top_k=1)
    assert metrics["precision_at_1"] == 1.0
    assert metrics["spearman_rho"] > 0.9
