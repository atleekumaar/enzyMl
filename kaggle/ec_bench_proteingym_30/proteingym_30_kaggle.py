"""Large-Scale 30-Assay ProteinGym DMS Benchmark (up to 4,500 Variants) on Kaggle T4 GPU.

Streams genbio-ai/ProteinGYM-DMS (columns: sequences, labels, fold_id) from HF Hub.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import spearmanr
from transformers import AutoModelForMaskedLM, AutoTokenizer

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

WORK_DIR = Path("/kaggle/working")


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    mdl = AutoModelForMaskedLM.from_pretrained("facebook/esm2_t33_650M_UR50D", torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    ds = load_dataset("genbio-ai/ProteinGYM-DMS", split="train", streaming=True)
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
                if len(b) < 120:
                    b.append({"seq": s_clean, "dms_score": float(labels_val)})
        full_buckets = [k for k, v in assay_buckets.items() if len(v) >= 120]
        if len(full_buckets) >= 30 or idx >= 120000 or (time.perf_counter() - t0) > 180:
            break

    chosen = [k for k in sorted(assay_buckets.keys(), key=lambda x: len(assay_buckets[x]), reverse=True) if len(assay_buckets[k]) >= 60][:30]
    assay_results = []
    for key in chosen:
        vlist = assay_buckets[key]
        seqs = [v["seq"] for v in vlist]
        y = np.array([v["dms_score"] for v in vlist], dtype=np.float32)

        # Score each sequence via mean log-likelihood over observed tokens (batch_size=16)
        preds = []
        with torch.no_grad():
            for i in range(0, len(seqs), 16):
                batch = seqs[i:i + 16]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=802).to(device)
                logits = mdl(**enc).logits.float()
                lp = torch.log_softmax(logits, dim=-1)
                tok_lp = torch.gather(lp, 2, enc["input_ids"].unsqueeze(-1)).squeeze(-1)
                mask = enc["attention_mask"].float()
                seq_lp = (tok_lp * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                preds.extend(seq_lp.cpu().numpy().tolist())

        p = np.array(preds, dtype=np.float32)
        if np.std(y) == 0 or np.std(p) == 0:
            continue
        rho = float(spearmanr(y, p).statistic)
        if not np.isfinite(rho):
            continue
        med = float(np.median(y))
        prec10 = float(np.mean(y[np.argsort(p)[-10:]] > med))
        assay_results.append({
            "assay": key,
            "n_variants": len(vlist),
            "seq_len": len(seqs[0]),
            "spearman_rho": round(rho, 4),
            "precision_at_10": round(prec10, 4),
        })

    rhos = [r["spearman_rho"] for r in assay_results]
    out = {
        "seed": SEED,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_assays": len(assay_results),
        "total_variants": int(sum(r["n_variants"] for r in assay_results)),
        "mean_spearman_rho": round(float(np.mean(rhos)), 4) if rhos else None,
        "median_spearman_rho": round(float(np.median(rhos)), 4) if rhos else None,
        "mean_precision_at_10": round(float(np.mean([r["precision_at_10"] for r in assay_results])), 4) if assay_results else None,
        "assays": assay_results,
    }
    (WORK_DIR / "proteingym_30assay_registry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "assays"}, indent=2))


if __name__ == "__main__":
    main()
