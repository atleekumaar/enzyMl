"""Generate publication-quality 300 DPI figures from verified experiment outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG_DIR = REPORTS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_fig1() -> None:
    df = pd.read_csv(REPORTS / "bundled_level4_weighted_f1_summary.csv").set_index("model")
    order = [
        "stacked",
        "majority-voting-learnt",
        "blastp",
        "enzbert-learnt",
        "proteinbert-learnt",
        "ecrecer",
        "clean-supcon",
        "deepectransformer-learnt",
        "ecpred",
    ]
    sub = df.loc[order, ["test_100", "test_30", "price149_30"]].fillna(0.0)
    x = np.arange(len(sub))
    w = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 4.5), dpi=300)
    ax.bar(x - w, sub["test_100"], w, label="Swiss-Prot 2023-01 (100% ID)", color="#1f4e78")
    ax.bar(x, sub["test_30"], w, label="Swiss-Prot 2023-01 (30% ID)", color="#3b82f6")
    ax.bar(x + w, sub["price149_30"], w, label="Price-149 (30% ID, Hard)", color="#f59e0b")

    ax.set_xticks(x)
    ax.set_xticklabels(sub.index, rotation=28, ha="right")
    ax.set_ylabel("Level-4 Weighted F1")
    ax.set_title("EC-Bench Reproduced Baselines: Homology Drop Across 100% vs. 30% Splits")
    ax.set_ylim(0, 0.72)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_ecbench_homology_drop.png", dpi=300)
    plt.close(fig)


def make_fig2() -> None:
    ext = json.loads((REPORTS / "kaggle_extensions_v2" / "kaggle_extensions_registry.json").read_text())
    g = ext["ablation1_gating"]
    rc_test = ext["ablation2_abstention"]["test_ec"]
    rc_price = ext["ablation2_abstention"]["price_149"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)

    # Panel (a): Gating Calibration
    bars = ["Uncalibrated\nECE", "Temp-Scaled\nECE (T=0.45)", "FDR\n(@0.5)"]
    vals = [g["ece_uncalibrated"], g["ece_calibrated"], g["fdr_at_0.5"]]
    colors = ["#ef4444", "#10b981", "#3b82f6"]
    b = ax1.bar(bars, vals, color=colors, width=0.52)
    for rect, v in zip(b, vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax1.set_ylim(0, 0.17)
    ax1.set_ylabel("Error / Rate (lower is better)")
    ax1.set_title(f"(a) Enzyme Gate Calibration (AUROC={g['auroc']:.3f})")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): Risk-Coverage
    ax2.plot(
        [p["coverage"] * 100 for p in rc_test],
        [p["l1_selective_acc"] for p in rc_test],
        marker="o",
        linewidth=2.2,
        color="#1f4e78",
        label="test_ec (n=468)",
    )
    ax2.plot(
        [p["coverage"] * 100 for p in rc_price],
        [p["l1_selective_acc"] for p in rc_price],
        marker="s",
        linewidth=2.2,
        color="#f59e0b",
        label="price-149 (n=149)",
    )
    ax2.invert_xaxis()
    ax2.set_xlabel("Coverage (%) [100% = No Abstention -> 20% = High Confidence]")
    ax2.set_ylabel("Level-1 Selective Accuracy")
    ax2.set_title("(b) Selective Abstention Risk-Coverage Curve")
    ax2.set_ylim(0.65, 1.0)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_calibration_and_abstention.png", dpi=300)
    plt.close(fig)


def make_fig3() -> None:
    ext = json.loads((REPORTS / "kaggle_extensions_v2" / "kaggle_extensions_registry.json").read_text())
    fus = ext["ablation3_seq_struct_fusion"]
    modes = ["structure", "sequence", "fused"]
    labels = ["Structure-Only\n(AlphaFold 14-D CA)", "Sequence-Only\n(ESM-2 35M)", "Concatenated\nFusion"]
    means = [fus[m]["cv5_l1_wf1_mean"] for m in modes]
    stds = [fus[m]["cv5_l1_wf1_std"] for m in modes]

    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=300)
    b = ax.bar(labels, means, yerr=stds, capsize=6, color=["#64748b", "#2563eb", "#0d9488"], width=0.5)
    for rect, m, s in zip(b, means, stds):
        ax.text(rect.get_x() + rect.get_width() / 2, m + s + 0.02, f"{m:.3f}±{s:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("5-Fold CV Level-1 Weighted F1")
    ax.set_title(f"Sequence vs. Global Structure vs. Fusion (n={fus['sequence']['n_samples']})")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_seq_struct_fusion.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated 3 figures in", FIG_DIR)
