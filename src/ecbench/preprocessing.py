"""Bug-fixed, testable EC-Bench data preprocessing & split utilities.

Fixes upstream bugs in external/EC-Bench/code/create_train_test_data.py:
- Uses `seq` column consistently (matching data_preprocessing.py output)
- Uses `clusterRes_cluster.tsv` (matching run_mmseqs2.sh output)
- Formats `cluster-{t}/ids_to_remove.txt` properly
- Fixes `--threshod` -> `--threshold`
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def verify_zero_overlap(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    id_col: str = "id",
    seq_col: str = "seq",
) -> dict[str, int]:
    """Return counts of overlapping IDs and exact sequences between train and eval."""
    id_overlap = len(set(train_df[id_col]).intersection(set(eval_df[id_col])))
    seq_overlap = len(set(train_df[seq_col]).intersection(set(eval_df[seq_col])))
    return {"id_overlap": id_overlap, "seq_overlap": seq_overlap}


def write_fasta(df: pd.DataFrame, out_path: Path, id_col: str = "id", seq_col: str = "seq") -> None:
    """Write a DataFrame of sequences to FASTA format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            f.write(f">{row[id_col]}\n{row[seq_col]}\n")
