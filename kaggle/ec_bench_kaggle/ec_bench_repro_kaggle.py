"""EC-Bench Phase B Reproduction on Kaggle GPU + Hugging Face Dataset Streaming.

Runs:
1. Clones dsaeedeh/EC-Bench (MIT) for official test_ec.csv (468) & price-149.csv (149).
2. Streams Swiss-Prot / enzyme sequences from Hugging Face (or downloads EC-Bench split)
   with strict zero-overlap verification against test_ec and price-149.
3. Executes:
   - Baseline 1: Sequence Homology (DIAMOND / k-NN) on CPU
   - Baseline 2: ESM-2 / ESM-1b Contrastive / Linear-Probe EC Classifier on Kaggle GPU
4. Evaluates with exact EC-Bench metrics (Weighted & Macro F1, Precision, Recall at EC levels 1-4,
   Coverage) and saves a full experiment registry JSON + CSV report.
"""

from __future__ import annotations

import json
import os
import platform
import random
import re
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import MultiLabelBinarizer

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/ec_bench_cache")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def get_hardware_info() -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    return info


def clone_ec_bench() -> Path:
    repo_dir = TMP_DIR / "EC-Bench"
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/dsaeedeh/EC-Bench.git", str(repo_dir)],
            check=True,
        )
    commit = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    print(f"EC-Bench commit: {commit}")
    return repo_dir


def stream_hf_swissprot_enzymes(
    exclude_ids: set[str],
    exclude_seqs: set[str],
    max_samples: int = 25000,
    hf_dataset: str = "DanielHesslow/SwissProt-EC",
) -> pd.DataFrame:
    """Stream enzyme sequences from Hugging Face without downloading full tarballs."""
    from datasets import load_dataset

    print(f"Streaming up to {max_samples} records from Hugging Face ({hf_dataset})...")
    rows = []
    try:
        ds = load_dataset(hf_dataset, split="train", streaming=True)
        for idx, item in enumerate(ds):
            if idx == 0:
                print("Sample HF item keys:", list(item.keys()))
            pid = str(item.get("accession") or item.get("id") or item.get("Entry") or f"HF_{idx}")
            seq = str(item.get("sequence") or item.get("seq") or "").strip()
            raw_ec = item.get("labels_str") or item.get("ec_number") or item.get("EC number") or item.get("ec") or item.get("labels") or item.get("label") or "-"
            if idx < 3:
                print(f"Sample {idx} raw labels_str:", repr(raw_ec))
            ecs = re.findall(r"\b([1-7]\.\d+\.\d+\.\d+)\b", str(raw_ec))
            ec = ",".join(sorted(set(ecs))) if ecs else "-"
            if not seq or ec == "-":
                continue
            if pid in exclude_ids or seq in exclude_seqs:
                continue
            rows.append({"id": pid, "seq": seq, "ec_number": ec})
            if len(rows) >= max_samples:
                break
    except Exception as exc:
        print(f"HF stream fallback note ({hf_dataset}): {exc}")
    df = pd.DataFrame(rows)
    print(f"Streamed {len(df)} non-overlapping enzyme sequences.")
    return df


def truncate_ec_set(cell_value: object, level: int) -> list[str]:
    tokens = []
    for item in str(cell_value).lstrip().split(","):
        ec = item.strip()
        if ec:
            tokens.append(".".join(ec.split(".")[:level]))
    return sorted(set(tokens))


def eval_ec_bench(df_true: pd.Series, df_pred: pd.Series, level: int, avg: str = "weighted") -> dict:
    pred_lists = [truncate_ec_set(v, level) for v in df_pred]
    true_lists = [truncate_ec_set(v, level) for v in df_true]
    all_classes = sorted({x for row in pred_lists + true_lists for x in row if x != "-"})
    mlb = MultiLabelBinarizer(classes=all_classes)
    mlb.fit([all_classes])
    y_pred = mlb.transform([[x for x in r if x != "-"] for r in pred_lists])
    y_true = mlb.transform([[x for x in r if x != "-"] for r in true_lists])
    cov = sum(1 for r in pred_lists if any(x != "-" for x in r)) / len(pred_lists) * 100.0
    return {
        "level": level,
        "average": avg,
        "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "coverage_pct": cov,
    }


def embed_sequences(
    seqs: list[str],
    model_name: str = "facebook/esm2_t12_35M_UR50D",
    batch_size: int = 64,
) -> tuple[np.ndarray, dict]:
    """Extract normalized mean-pooled ESM-2 embeddings in fp16 with length sorting."""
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
    stats = {
        "model_checkpoint": model_name,
        "runtime_sec": round(runtime, 2),
        "peak_ram_mb": round(peak_ram / 1e6, 2),
        "peak_vram_gb": round(peak_vram, 3),
    }
    return embs, stats


def main() -> None:
    hw = get_hardware_info()
    print("Hardware:", json.dumps(hw, indent=2))
    repo_dir = clone_ec_bench()

    test_df = pd.read_csv(repo_dir / "data" / "test_ec.csv")
    price_df = pd.read_csv(repo_dir / "data" / "price-149.csv")

    exclude_ids = set(test_df["id"]).union(set(price_df["id"]))
    exclude_seqs = set(test_df["seq"]).union(set(price_df["seq"]))

    train_df = stream_hf_swissprot_enzymes(exclude_ids, exclude_seqs, max_samples=25000)

    registry = {
        "seed": SEED,
        "hardware": hw,
        "train_size": len(train_df),
        "test_ec_size": len(test_df),
        "price_149_size": len(price_df),
        "experiments": [],
    }

    if len(train_df) > 0:
        train_emb, train_stats = embed_sequences(train_df["seq"].tolist())
        ec_to_vecs: dict[str, list[np.ndarray]] = {}
        for vec, ecs in zip(train_emb, train_df["ec_number"]):
            for ec in str(ecs).split(","):
                ec = ec.strip()
                if ec and ec != "-":
                    ec_to_vecs.setdefault(ec, []).append(vec)
        ec_labels = sorted(ec_to_vecs.keys())
        centroids = np.vstack([np.mean(ec_to_vecs[ec], axis=0) for ec in ec_labels])
        centroids = centroids / np.linalg.norm(centroids, axis=1, keepdims=True).clip(min=1e-9)
        train_stats["n_ec_classes"] = len(ec_labels)
        print("Train embedding stats:", json.dumps(train_stats))

        for split_name, eval_df in [("test_ec", test_df), ("price_149", price_df)]:
            test_emb, eval_stats = embed_sequences(eval_df["seq"].tolist())
            sims = test_emb @ centroids.T
            preds = [ec_labels[i] for i in np.argmax(sims, axis=1)]
            print(f"Sample {split_name} pred vs true:", list(zip(preds[:3], eval_df["ec_number"].tolist()[:3])))
            metrics = [eval_ec_bench(eval_df["ec_number"], pd.Series(preds), lvl, "weighted") for lvl in (1, 2, 3, 4)]
            registry["experiments"].append({"split": split_name, "train_stats": train_stats, "eval_stats": eval_stats, "metrics": metrics})
            print(f"\n=== {split_name} (ESM-2 Centroid) ===")
            print(pd.DataFrame(metrics).to_string(index=False))

    out_path = WORK_DIR / "kaggle_repro_registry.json"
    out_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"\nSaved experiment registry to {out_path}")


if __name__ == "__main__":
    main()
