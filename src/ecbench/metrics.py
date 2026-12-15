"""EC-Bench evaluation metrics matching external/EC-Bench/code/results.ipynb.

Preserves the exact multi-label binarization, EC-level truncation, weighted/macro
averaging, coverage, and majority-agreement definitions from the original benchmark.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import MultiLabelBinarizer


@dataclass(frozen=True)
class LevelMetrics:
    model: str
    level: int
    average: str
    f1: float
    precision: float
    recall: float
    coverage_pct: float


def _truncate_ec_set(cell_value: object, level: int) -> list[str]:
    """Split comma-separated EC strings and truncate each to `level` (1..4)."""
    raw = str(cell_value).lstrip()
    tokens: list[str] = []
    for item in raw.split(","):
        ec = item.strip()
        if not ec:
            continue
        truncated = ".".join(ec.split(".")[:level])
        tokens.append(truncated)
    # Preserve deterministic uniqueness
    return sorted(set(tokens))


def compute_level_metrics(
    df: pd.DataFrame,
    pred_col: str,
    level: int,
    average: str = "weighted",
    target_col: str = "ec_number",
) -> LevelMetrics:
    """Compute F1, Precision, Recall, and Coverage for one model column at EC `level`."""
    if level not in (1, 2, 3, 4):
        raise ValueError(f"EC level must be 1..4, got {level}")

    pred_lists: list[list[str]] = []
    true_lists: list[list[str]] = []
    all_classes: set[str] = set()
    non_empty_preds = 0

    for pred_val, true_val in zip(df[pred_col], df[target_col]):
        p_ecs = _truncate_ec_set(pred_val, level)
        t_ecs = _truncate_ec_set(true_val, level)
        if any(x != "-" for x in p_ecs):
            non_empty_preds += 1
        pred_lists.append(p_ecs)
        true_lists.append(t_ecs)
        all_classes.update(p_ecs)
        all_classes.update(t_ecs)

    all_classes.discard("-")
    classes_sorted = sorted(all_classes)

    mlb = MultiLabelBinarizer(classes=classes_sorted)
    mlb.fit([classes_sorted])

    # Filter out '-' before transforming so '-' maps to all-zeros vector
    y_pred = mlb.transform([[x for x in row if x != "-"] for row in pred_lists])
    y_true = mlb.transform([[x for x in row if x != "-"] for row in true_lists])

    precision = float(precision_score(y_true, y_pred, average=average, zero_division=0))
    recall = float(recall_score(y_true, y_pred, average=average, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average=average, zero_division=0))
    coverage_pct = (non_empty_preds / len(df) * 100.0) if len(df) else 0.0

    return LevelMetrics(
        model=pred_col,
        level=level,
        average=average,
        f1=f1,
        precision=precision,
        recall=recall,
        coverage_pct=coverage_pct,
    )


def evaluate_results_table(
    df: pd.DataFrame,
    model_cols: Sequence[str] | None = None,
    levels: Iterable[int] = (1, 2, 3, 4),
    average: str = "weighted",
    target_col: str = "ec_number",
) -> pd.DataFrame:
    """Evaluate all model columns in an EC-Bench results CSV across EC levels."""
    ignore_cols = {"id", target_col, "species", "seq"}
    if model_cols is None:
        model_cols = [c for c in df.columns if c not in ignore_cols]

    rows: list[dict[str, object]] = []
    for level in levels:
        for col in model_cols:
            m = compute_level_metrics(df, col, level=level, average=average, target_col=target_col)
            rows.append(
                {
                    "model": m.model,
                    "level": m.level,
                    "average": m.average,
                    "f1": m.f1,
                    "precision": m.precision,
                    "recall": m.recall,
                    "coverage_pct": m.coverage_pct,
                }
            )
    return pd.DataFrame(rows)


def compute_majority_agreement(
    df: pd.DataFrame,
    model_cols: Sequence[str] | None = None,
    ignore_cols: Sequence[str] = ("id", "ec_number", "species", "seq"),
) -> pd.DataFrame:
    """Compute per-model strict-majority agreement counts (Task 2 protocol)."""
    if model_cols is None:
        model_cols = [c for c in df.columns if c not in set(ignore_cols)]

    counts = {m: 0 for m in model_cols}
    for _, row in df.iterrows():
        all_preds: list[str] = []
        model_preds: dict[str, list[str]] = {}
        for m in model_cols:
            val = row[m]
            if isinstance(val, str) and val.strip() not in ("-", ""):
                preds = [ec.strip() for ec in val.split(",") if ec.strip()]
                all_preds.extend(preds)
                model_preds[m] = preds

        if all_preds:
            most_common_ec, count = Counter(all_preds).most_common(1)[0]
            if count > len(all_preds) / 2:
                for m, preds in model_preds.items():
                    if most_common_ec in preds:
                        counts[m] += 1

    return pd.DataFrame(
        {"model": list(counts.keys()), "agreement_count": list(counts.values())}
    )
