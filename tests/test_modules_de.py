"""Unit tests for EnzEngDB loader, Module D design filters, and Module E optimization loop."""

from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

from mutation.enzengdb_loader import load_single_point_variants, scaffold_holdout_split
from design.mpnn_scoring import (
    DesignCandidate,
    build_fixed_positions_mask,
    filter_design_candidate,
    select_pocket_design_positions,
)
from optimization.iterative_loop import IterativeEnzymeOptimizer


def test_enzengdb_loader_and_scaffold_split():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "enz.csv"
        pd.DataFrame(
            {
                "enzyme_name_from_paper": ["ScaffA", "ScaffA", "ScaffB"],
                "Uniprot_ID(if applicable)": ["U1", "U1", "U2"],
                "parent_aa": ["MKTAA", "MKTAA", "GGGG"],
                "aminoacid_mutations_from_parent": ["K2A", "K2A,T3G", "G2A"],
                "TTN (if applicable)": [120.0, 200.0, 50.0],
                "activity_for_reaction_% (if applicable)": [np.nan, np.nan, 45.0],
                "reaction_smiles": ["A>>B", "A>>B", "C>>D"],
                "doi": ["10.1/a", "10.1/a", "10.1/b"],
            }
        ).to_csv(p, index=False)

        df = load_single_point_variants(p)
        assert len(df) == 2  # excludes multi-mutant K2A,T3G
        tr, te = scaffold_holdout_split(df, {"ScaffB"})
        assert len(tr) == 1 and len(te) == 1


def test_module_d_and_e():
    coords = np.array(
        [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [25.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    plddt = np.array([95.0, 92.0, 90.0, 88.0], dtype=np.float32)

    fixed = build_fixed_positions_mask(4, [1], [4])
    assert fixed == [1, 4]
    pocket = select_pocket_design_positions(coords, [1], min_dist_a=4.0, max_dist_a=12.0)
    assert pocket == [2, 3]

    ok = DesignCandidate("v1", ("A2G",), -1.0, -0.5, True, 90.0)
    bad = DesignCandidate("v2", ("M1A",), 0.5, 0.1, False, 90.0)
    assert filter_design_candidate(ok) is True
    assert filter_design_candidate(bad) is False

    opt = IterativeEnzymeOptimizer("P1", "MKTAA", "PET", [1], coords, plddt)
    pos = opt.propose_positions()
    assert pos == [2, 3]
    ranked = opt.run_round(1, pos, {"K2A": 0.4, "T3G": -0.2}, {"K2A": 0.1, "T3G": 0.05})
    assert ranked.iloc[0]["mutation"] == "K2A"
    opt.ingest_experimental_feedback({"K2A": 1.5})
    assert opt.experimental_feedback["K2A"] == 1.5
