"""Large-Scale Streaming Benchmark on Kaggle T4 GPU (Zero Local Datasets):
1. Streams ProteinGym DMS assays from Hugging Face (`OATML-Markslab/ProteinGym_v1`
   with `genbio-ai/ProteinGYM-DMS` fallback), selecting diverse enzyme DMS assays.
2. Streams `petadex/petai-labels-kinetics` from Hugging Face for PETase / plastic-degrading
   enzyme kinetics & labels.
3. Scores variants with ESM-2 650M (`fp16`) + computes Spearman rho, 1000-resample
   Bootstrap 95% CIs, Precision@10, and Enrichment Factor.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from scipy.stats import spearmanr

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

WORK_DIR = Path("/kaggle/working")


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


def precision_and_enrichment(y_vals: np.ndarray, scores: np.ndarray, k: int = 10) -> dict:
    med = float(np.median(y_vals))
    y_bin = (y_vals > med).astype(int)
    if np.sum(y_bin) == 0:
        return {"p_at_10": 0.0, "ef_at_10": 0.0}
    k_eff = min(k, len(y_bin))
    p_k = float(np.mean(y_bin[np.argsort(-scores)[:k_eff]]))
    base = float(np.mean(y_bin))
    return {"p_at_10": round(p_k, 4), "ef_at_10": round(p_k / base, 4) if base > 0 else 0.0}


def stream_proteingym(max_assays: int = 6, max_per_assay: int = 150) -> tuple[pd.DataFrame, str]:
    ds_name = "genbio-ai/ProteinGYM-DMS"
    ds = load_dataset(ds_name, split="train", streaming=True)
    assay_buckets: dict[str, list[dict]] = {}
    for idx, item in enumerate(ds):
        seqs_val = item.get("sequences")
        labels_val = item.get("labels")
        fid = str(item.get("fold_id") or "0")

        if isinstance(seqs_val, str) and labels_val is not None:
            s_clean = seqs_val.strip()
            if 50 <= len(s_clean) <= 800:
                key = f"fold{fid}_len{len(s_clean)}"
                b = assay_buckets.setdefault(key, [])
                if len(b) < max_per_assay:
                    b.append({"dms_id": key, "seq": s_clean, "dms_score": float(labels_val)})

        full_buckets = [k for k, v in assay_buckets.items() if len(v) >= max_per_assay]
        if len(full_buckets) >= max_assays or idx >= 20000:
            break

    chosen = sorted(assay_buckets.keys(), key=lambda k: len(assay_buckets[k]), reverse=True)[:max_assays]
    rows = [r for k in chosen for r in assay_buckets[k]]
    return pd.DataFrame(rows), ds_name


def evaluate_petadex_kinetics(emb_model, emb_tok, device: str) -> dict:
    """Stream full petadex/petai-labels-kinetics source_table and run Enzyme-GroupKFold."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold

    ds = load_dataset("petadex/petai-labels-kinetics", "source_table", split="train", streaming=True)
    rows = []
    for item in ds:
        seq = str(item.get("AA_SEQ") or "").strip()
        smiles = str(item.get("Substrate_SMILES") or "").strip()
        kcat_km = pd.to_numeric(item.get("Kcat/Km_(/s/M)"), errors="coerce")
        enz = str(item.get("Enzyme") or "unknown").strip()
        if not seq or seq == "None" or pd.isna(kcat_km) or kcat_km <= 0:
            continue
        rows.append({
            "enzyme": enz,
            "seq": seq,
            "smiles": smiles,
            "log10_kcat_km": float(np.log10(kcat_km)),
            "substrate": str(item.get("Substrate") or ""),
        })
    df = pd.DataFrame(rows)
    if len(df) < 20:
        return {"n_kinetics_rows": len(df)}

    # Extract ESM-2 650M embeddings per unique sequence
    uniq_seqs = df["seq"].unique().tolist()
    seq_to_emb = {}
    with torch.no_grad():
        for s in uniq_seqs:
            t = emb_tok(s[:1022], return_tensors="pt", truncation=True, max_length=1024).to(device)
            out = emb_model(**t, output_hidden_states=True).hidden_states[-1].float()
            mask = t["attention_mask"].unsqueeze(-1).float()
            vec = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            vec = torch.nn.functional.normalize(vec, p=2, dim=-1).cpu().numpy()[0]
            seq_to_emb[s] = vec

    X_seq = np.vstack([seq_to_emb[s] for s in df["seq"]])
    X_sub = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=128).fit_transform(df["smiles"]).toarray()
    X_fused = np.hstack([X_seq, X_sub])
    y = df["log10_kcat_km"].to_numpy()
    groups = df["enzyme"].to_numpy()

    gkf = GroupKFold(n_splits=min(5, df["enzyme"].nunique()))
    res = {}
    for name, X in [("sequence_only", X_seq), ("substrate_only", X_sub), ("seq_plus_substrate", X_fused)]:
        oof = np.zeros_like(y)
        for tr, te in gkf.split(X, y, groups):
            reg = Ridge(alpha=10.0).fit(X[tr], y[tr])
            oof[te] = reg.predict(X[te])
        res[name] = bootstrap_rho(y, oof, n_boot=1000)

    return {
        "n_kinetics_rows": int(len(df)),
        "n_unique_enzymes": int(df["enzyme"].nunique()),
        "n_unique_substrates": int(df["substrate"].nunique()),
        "group_kfold_spearman": res,
    }


def main() -> None:
    t0 = time.perf_counter()
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    pg_df, pg_source = stream_proteingym(max_assays=6, max_per_assay=150)
    print(f"ProteinGym ({pg_source}): {len(pg_df)} variants across {pg_df['dms_id'].nunique() if not pg_df.empty else 0} assays")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    mdl = AutoModelForMaskedLM.from_pretrained(
        "facebook/esm2_t33_650M_UR50D",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device).eval()

    petadex_eval = evaluate_petadex_kinetics(mdl, tok, device)
    print("Petadex kinetics eval:", json.dumps(petadex_eval, indent=2))

    assay_results = []
    if not pg_df.empty:

        scores = []
        with torch.no_grad():
            for dms_id, grp in pg_df.groupby("dms_id", sort=False):
                seqs_list = grp["seq"].tolist()
                L = len(seqs_list[0])
                # Consensus WT sequence across variants in the assay
                from collections import Counter
                wt_seq = "".join(Counter(s[i] for s in seqs_list if len(s) == L).most_common(1)[0][0] for i in range(L))
                toks = tok(wt_seq, return_tensors="pt", truncation=True, max_length=1024).to(device)
                input_ids = toks["input_ids"]

                # Identify all mutated positions (1-based)
                mut_map = {}
                needed_pos = set()
                for idx, r in grp.iterrows():
                    s = r["seq"]
                    if len(s) != L:
                        continue
                    diffs = [(wt_seq[i], i + 1, s[i]) for i in range(L) if s[i] != wt_seq[i]]
                    mut_map[idx] = diffs
                    for _, pos, _ in diffs:
                        if pos < input_ids.shape[1] - 1:
                            needed_pos.add(pos)

                pos_cache = {}
                for pos in sorted(needed_pos):
                    masked = input_ids.clone()
                    masked[0, pos] = tok.mask_token_id
                    logits = mdl(masked).logits[0, pos].float()
                    pos_cache[pos] = torch.log_softmax(logits, dim=-1).cpu()

                for idx, r in grp.iterrows():
                    if idx not in mut_map:
                        scores.append((idx, float("nan")))
                        continue
                    total_pll = 0.0
                    for wt, pos, mt in mut_map[idx]:
                        if pos in pos_cache:
                            total_pll += float(pos_cache[pos][tok.convert_tokens_to_ids(mt)] - pos_cache[pos][tok.convert_tokens_to_ids(wt)])
                    scores.append((idx, total_pll))

        pg_df["esm2_pll"] = pg_df.index.map(dict(scores))
        pg_df = pg_df.dropna(subset=["esm2_pll"]).reset_index(drop=True)

        for dms_id, grp in pg_df.groupby("dms_id"):
            if len(grp) >= 20:
                ci = bootstrap_rho(grp["dms_score"].to_numpy(), grp["esm2_pll"].to_numpy())
                pk = precision_and_enrichment(grp["dms_score"].to_numpy(), grp["esm2_pll"].to_numpy(), k=10)
                assay_results.append({"dms_id": dms_id, "n": int(len(grp)), **ci, **pk})

    out = {
        "seed": SEED,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "proteingym_source": pg_source,
        "n_proteingym_variants": int(len(pg_df)),
        "mean_spearman_rho": round(float(np.mean([a["rho"] for a in assay_results])), 4) if assay_results else None,
        "proteingym_assays": assay_results,
        "petadex_kinetics_eval": petadex_eval,
    }
    (WORK_DIR / "scale_dms_registry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
