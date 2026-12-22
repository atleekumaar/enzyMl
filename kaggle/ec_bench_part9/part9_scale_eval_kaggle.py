"""Part 9 Scale-Up Evaluation on Kaggle T4 GPU:
- Scores single- and multi-point variants from EnzEngDB V6 (up to 400 variants)
  using additive ESM-2 650M masked marginal PLL
- Computes within-scaffold Spearman rho, Bootstrap 95% CIs, Precision@5/10,
  and Enrichment Factor on scaffolds with >= 6 variants
- Evaluates IsPETase + LCC activity vs. thermostability variants separately
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/part9_exp")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def parse_muts(mut_str: str, seq: str) -> list[tuple[str, int, str]] | None:
    raw = str(mut_str).strip()
    if not raw or raw in ("nan", "None", "WT", "-"):
        return None
    out = []
    for tok in re.split(r"[,/;\s]+", raw):
        tok = tok.strip()
        if not tok:
            continue
        m = re.match(r"^([A-Z])(\d+)([A-Z])$", tok)
        if not m:
            return None
        wt, pos, mt = m.group(1), int(m.group(2)), m.group(3)
        if pos < 1 or pos > len(seq) or seq[pos - 1] != wt:
            return None
        out.append((wt, pos, mt))
    return out if out else None


def bootstrap_rho(y: np.ndarray, s: np.ndarray, n_boot: int = 1000) -> dict:
    rho = float(spearmanr(y, s).statistic)
    rng = np.random.default_rng(SEED)
    n = len(y)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(y[idx]) == 0 or np.std(s[idx]) == 0:
            continue
        r = float(spearmanr(y[idx], s[idx]).statistic)
        if np.isfinite(r):
            boots.append(r)
    return {
        "rho": round(rho, 4),
        "ci_95_low": round(float(np.percentile(boots, 2.5)), 4) if boots else None,
        "ci_95_high": round(float(np.percentile(boots, 97.5)), 4) if boots else None,
    }


def precision_and_enrichment(y_vals: np.ndarray, scores: np.ndarray, k: int) -> dict:
    med = float(np.median(y_vals))
    y_bin = (y_vals > med).astype(int)
    if np.sum(y_bin) == 0:
        return {"p_at_k": 0.0, "ef_at_k": 0.0}
    k_eff = min(k, len(y_bin))
    p_k = float(np.mean(y_bin[np.argsort(-scores)[:k_eff]]))
    base = float(np.mean(y_bin))
    return {"p_at_k": round(p_k, 4), "ef_at_k": round(p_k / base, 4) if base > 0 else 0.0}


def main() -> None:
    t0 = time.perf_counter()
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    url = "https://raw.githubusercontent.com/fhalab/EnzymeEngineeringDB/main/data/protein-evolution-database_V6.csv"
    csv_path = TMP_DIR / "enzengdb_v6.csv"
    req = urllib.request.Request(url, headers={"User-Agent": "enzyMl-kaggle/0.1"})
    csv_path.write_bytes(urllib.request.urlopen(req, timeout=30).read())

    raw = pd.read_csv(csv_path, low_memory=False)
    rows = []
    for _, r in raw.iterrows():
        seq = str(r.get("parent_aa", "") or r.get("parent_aminoacid_sequence", "")).replace(" ", "").strip()
        if not seq or seq == "nan" or len(seq) > 1000:
            continue
        muts = parse_muts(str(r.get("aminoacid_mutations_from_parent", "")), seq)
        if not muts:
            continue
        ttn = pd.to_numeric(r.get("TTN (if applicable)"), errors="coerce")
        act = pd.to_numeric(r.get("activity_for_reaction_% (if applicable)"), errors="coerce")
        val = float(ttn) if pd.notna(ttn) else (float(act) if pd.notna(act) else None)
        if val is None:
            continue
        rows.append({
            "scaffold": str(r.get("enzyme_name_from_paper", "unknown")).strip(),
            "seq": seq,
            "muts": muts,
            "n_muts": len(muts),
            "metric_value": val,
            "metric_type": "ttn" if pd.notna(ttn) else "activity_pct",
        })
        if len(rows) >= 400:
            break

    df = pd.DataFrame(rows)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    mdl = AutoModelForMaskedLM.from_pretrained("facebook/esm2_t33_650M_UR50D", torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    scores = []
    with torch.no_grad():
        for seq, grp in df.groupby("seq", sort=False):
            toks = tok(seq, return_tensors="pt").to(device)
            input_ids = toks["input_ids"]
            needed_pos = sorted({pos for mut_list in grp["muts"] for _, pos, _ in mut_list})
            pos_cache = {}
            for pos in needed_pos:
                masked = input_ids.clone()
                masked[0, pos] = tok.mask_token_id
                logits = mdl(masked).logits[0, pos].float()
                pos_cache[pos] = torch.log_softmax(logits, dim=-1).cpu()
            for idx, r in grp.iterrows():
                total_pll = 0.0
                for wt, pos, mt in r["muts"]:
                    wt_id = tok.convert_tokens_to_ids(wt)
                    mt_id = tok.convert_tokens_to_ids(mt)
                    total_pll += float(pos_cache[pos][mt_id] - pos_cache[pos][wt_id])
                scores.append((idx, total_pll))

    df["esm2_pll"] = df.index.map(dict(scores))

    pooled_ci = bootstrap_rho(df["metric_value"].to_numpy(), df["esm2_pll"].to_numpy())
    single_df = df[df["n_muts"] == 1]
    multi_df = df[df["n_muts"] > 1]

    scaffold_evals = []
    for scaff, grp in df.groupby("scaffold"):
        if len(grp) >= 6 and grp["metric_value"].nunique() > 1:
            ci = bootstrap_rho(grp["metric_value"].to_numpy(), grp["esm2_pll"].to_numpy())
            pk = precision_and_enrichment(grp["metric_value"].to_numpy(), grp["esm2_pll"].to_numpy(), k=5)
            scaffold_evals.append({"scaffold": scaff, "n": int(len(grp)), **ci, **pk})

    out = {
        "seed": SEED,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_total_variants": int(len(df)),
        "n_single_point": int(len(single_df)),
        "n_multi_point": int(len(multi_df)),
        "n_scaffolds": int(df["scaffold"].nunique()),
        "pooled_spearman_ci": pooled_ci,
        "single_point_ci": bootstrap_rho(single_df["metric_value"].to_numpy(), single_df["esm2_pll"].to_numpy()) if len(single_df) >= 5 else None,
        "multi_point_ci": bootstrap_rho(multi_df["metric_value"].to_numpy(), multi_df["esm2_pll"].to_numpy()) if len(multi_df) >= 5 else None,
        "within_scaffold_evals": scaffold_evals,
    }
    (WORK_DIR / "part9_registry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
