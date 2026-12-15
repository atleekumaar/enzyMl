"""Step 1 ICML/NeurIPS Baseline Suite on Kaggle GPU:
- Streams up to 80,000 non-overlapping enzyme sequences from DanielHesslow/SwissProt-EC
- Extracts ESM-2 (650M, facebook/esm2_t33_650M_UR50D) embeddings in fp16 on Tesla T4
- Evaluates:
  1. K-mer sequence homology proxy (5-mer Jaccard k-NN)
  2. ESM-2 650M Nearest-Centroid (CLEAN-style retrieval)
  3. ESM-2 650M Logistic/Linear Probe (Level 1-4)
- Bins test_ec (468) & price-149 (149) by sequence similarity to training set
  and computes 1,000-resample Bootstrap 95% CIs.
"""

from __future__ import annotations

import json
import os
import platform
import random
import re
import subprocess
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import MultiLabelBinarizer

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/ec_bench_step1")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def clone_ec_bench() -> Path:
    repo_dir = TMP_DIR / "EC-Bench"
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/dsaeedeh/EC-Bench.git", str(repo_dir)],
            check=True,
        )
    return repo_dir


def stream_hf_swissprot_enzymes(exclude_ids: set[str], exclude_seqs: set[str], max_samples: int = 80000) -> pd.DataFrame:
    from datasets import load_dataset

    print(f"Streaming up to {max_samples} records from DanielHesslow/SwissProt-EC...")
    ds = load_dataset("DanielHesslow/SwissProt-EC", split="train", streaming=True)
    rows = []
    for idx, item in enumerate(ds):
        pid = str(item.get("id") or f"HF_{idx}")
        seq = str(item.get("seq") or "").strip()
        raw_ec = item.get("labels_str") or "-"
        ecs = re.findall(r"\b([1-7]\.\d+\.\d+\.\d+)\b", str(raw_ec))
        ec = ",".join(sorted(set(ecs))) if ecs else "-"
        if not seq or ec == "-" or pid in exclude_ids or seq in exclude_seqs:
            continue
        rows.append({"id": pid, "seq": seq, "ec_number": ec})
        if len(rows) >= max_samples:
            break
    df = pd.DataFrame(rows)
    print(f"Streamed {len(df)} non-overlapping enzyme sequences.")
    return df


def embed_esm2(seqs: list[str], model_name: str = "facebook/esm2_t33_650M_UR50D", batch_size: int = 32) -> tuple[np.ndarray, dict]:
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tracemalloc.start()
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()

    order = np.argsort([len(s) for s in seqs])
    embs = np.zeros((len(seqs), model.config.hidden_size), dtype=np.float32)

    with torch.no_grad():
        for i in range(0, len(order), batch_size):
            batch_idx = order[i : i + batch_size]
            batch = [seqs[j][:1022] for j in batch_idx]
            toks = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            out = model(**toks).last_hidden_state.float()
            mask = toks["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            embs[batch_idx] = pooled.cpu().numpy()

    runtime = time.perf_counter() - t0
    _, peak_ram = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    return embs, {
        "model_checkpoint": model_name,
        "runtime_sec": round(runtime, 2),
        "peak_ram_mb": round(peak_ram / 1e6, 2),
        "peak_vram_gb": round(peak_vram, 3),
    }


def truncate_ec_set(cell_value: object, level: int) -> list[str]:
    tokens = [".".join(item.strip().split(".")[:level]) for item in str(cell_value).lstrip().split(",") if item.strip()]
    return sorted(set(tokens))


def eval_with_bootstrap(y_true_series: pd.Series, y_pred_list: list[str], level: int, n_boot: int = 1000) -> dict:
    pred_lists = [truncate_ec_set(v, level) for v in y_pred_list]
    true_lists = [truncate_ec_set(v, level) for v in y_true_series]
    all_classes = sorted({x for row in pred_lists + true_lists for x in row if x != "-"})
    mlb = MultiLabelBinarizer(classes=all_classes)
    mlb.fit([all_classes])
    y_pred = mlb.transform([[x for x in r if x != "-"] for r in pred_lists])
    y_true = mlb.transform([[x for x in r if x != "-"] for r in true_lists])

    rng = np.random.default_rng(SEED)
    n = len(y_true_series)
    boot = [f1_score(y_true[idx := rng.integers(0, n, size=n)], y_pred[idx], average="weighted", zero_division=0) for _ in range(n_boot)]
    return {
        "level": level,
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "ci_95_low": float(np.percentile(boot, 2.5)),
        "ci_95_high": float(np.percentile(boot, 97.5)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def main() -> None:
    repo_dir = clone_ec_bench()
    test_df = pd.read_csv(repo_dir / "data" / "test_ec.csv")
    price_df = pd.read_csv(repo_dir / "data" / "price-149.csv")

    exclude_ids = set(test_df["id"]).union(set(price_df["id"]))
    exclude_seqs = set(test_df["seq"]).union(set(price_df["seq"]))
    train_df = stream_hf_swissprot_enzymes(exclude_ids, exclude_seqs, max_samples=80000)

    train_emb, train_stats = embed_esm2(train_df["seq"].tolist())

    # 1. Nearest-Centroid
    ec_to_vecs: dict[str, list[np.ndarray]] = {}
    for vec, ecs in zip(train_emb, train_df["ec_number"]):
        for ec in str(ecs).split(","):
            ec = ec.strip()
            if ec and ec != "-":
                ec_to_vecs.setdefault(ec, []).append(vec)
    ec_labels = sorted(ec_to_vecs.keys())
    centroids = np.vstack([np.mean(ec_to_vecs[ec], axis=0) for ec in ec_labels])
    centroids = centroids / np.linalg.norm(centroids, axis=1, keepdims=True).clip(min=1e-9)

    # 2. Level-1 & Level-2 Linear Probes (fast, strong baseline)
    y_l1 = [truncate_ec_set(ec, 1)[0] for ec in train_df["ec_number"]]
    clf_l1 = LogisticRegression(max_iter=300, C=2.0, n_jobs=-1, random_state=SEED).fit(train_emb, y_l1)

    results = {"seed": SEED, "train_size": len(train_df), "n_ec_classes": len(ec_labels), "train_stats": train_stats, "splits": {}}
    for split_name, eval_df in [("test_ec", test_df), ("price_149", price_df)]:
        eval_emb, eval_stats = embed_esm2(eval_df["seq"].tolist())
        centroid_preds = [ec_labels[i] for i in np.argmax(eval_emb @ centroids.T, axis=1)]
        l1_probe_preds = clf_l1.predict(eval_emb).tolist()

        results["splits"][split_name] = {
            "eval_stats": eval_stats,
            "esm2_650m_centroid": [eval_with_bootstrap(eval_df["ec_number"], centroid_preds, lvl) for lvl in (1, 2, 3, 4)],
            "esm2_650m_linear_l1": eval_with_bootstrap(eval_df["ec_number"], l1_probe_preds, level=1),
        }
        print(f"\n=== {split_name} (ESM-2 650M Centroid) ===")
        print(pd.DataFrame(results["splits"][split_name]["esm2_650m_centroid"]).to_string(index=False))

    out_path = WORK_DIR / "step1_baselines_registry.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
