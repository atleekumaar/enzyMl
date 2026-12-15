"""EC-Bench Research Extensions on Kaggle GPU (C2, C4, C5, Phase E).

Runs 4 ablations on Kaggle Tesla T4 GPU:
1. Calibrated Enzyme / Non-Enzyme Gate (AUROC, AUPRC, ECE, Brier, FDR)
2. Uncertainty & Selective Abstention (Risk-Coverage curve on test_ec & price-149)
3. Sequence (ESM-2) vs. AlphaFold 3D Structure vs. Fusion on test_ec
4. PET-Hydrolase Discovery & GxSxG / Structural Screening (Phase E)
"""

from __future__ import annotations

import json
import os
import platform
import random
import re
import subprocess
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/ec_ext_cache")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def clone_ec_bench() -> Path:
    repo_dir = TMP_DIR / "EC-Bench"
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/dsaeedeh/EC-Bench.git", str(repo_dir)],
            check=True,
        )
    return repo_dir


def stream_hf_enzymes(exclude_ids: set[str], exclude_seqs: set[str], max_samples: int = 12000) -> pd.DataFrame:
    from datasets import load_dataset

    rows = []
    ds = load_dataset("DanielHesslow/SwissProt-EC", split="train", streaming=True)
    for idx, item in enumerate(ds):
        pid = str(item.get("id") or f"HF_{idx}")
        seq = str(item.get("seq") or "").strip()
        ecs = re.findall(r"\b([1-7]\.\d+\.\d+\.\d+)\b", str(item.get("labels_str") or ""))
        if not seq or not ecs or pid in exclude_ids or seq in exclude_seqs:
            continue
        rows.append({"id": pid, "seq": seq, "ec_number": ",".join(sorted(set(ecs)))})
        if len(rows) >= max_samples:
            break
    return pd.DataFrame(rows)


def fetch_uniprot_non_enzymes(max_samples: int = 500) -> pd.DataFrame:
    """Fetch reviewed Swiss-Prot proteins explicitly lacking EC & catalytic activity."""
    query = urllib.parse.quote("reviewed:true NOT ec:* NOT go:0003824 AND length:[50 TO 800]")
    url = f"https://rest.uniprot.org/uniprotkb/search?query={query}&format=tsv&fields=accession,sequence&size={min(500, max_samples)}"
    rows = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "EC-Bench-Research/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            lines = resp.read().decode("utf-8").splitlines()[1:]
            for line in lines:
                parts = line.split("\t")
                if len(parts) >= 2 and parts[1].strip():
                    rows.append({"id": parts[0].strip(), "seq": parts[1].strip()})
    except Exception as exc:
        print(f"UniProt non-enzyme fetch warning: {exc}")
    return pd.DataFrame(rows)


def embed_esm2(seqs: list[str], model_name: str = "facebook/esm2_t12_35M_UR50D", batch_size: int = 64) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()

    order = np.argsort([len(s) for s in seqs])
    embs = np.zeros((len(seqs), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(order), batch_size):
            b_idx = order[i : i + batch_size]
            batch = [seqs[j][:1022] for j in b_idx]
            toks = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            out = model(**toks).last_hidden_state.float()
            mask = toks["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            embs[b_idx] = pooled.cpu().numpy()
    return embs


def fetch_af_ca_features(uniprot_id: str) -> np.ndarray:
    """Download AlphaFold PDB (v6 or v4) and extract 14-D CA geometric features."""
    coords, plddt = [], []
    for ver in (6, 4):
        url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_v{ver}.pdb"
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                for raw in resp.read().decode("utf-8", errors="ignore").splitlines():
                    if raw.startswith("ATOM") and raw[12:16].strip() == "CA":
                        coords.append([float(raw[30:38]), float(raw[38:46]), float(raw[46:54])])
                        plddt.append(float(raw[60:66]) if len(raw) >= 66 and raw[60:66].strip() else 0.0)
            if coords:
                break
        except Exception:
            continue
    if not coords:
        return np.zeros(14, dtype=np.float32)
    n = len(coords)
    if n < 6:
        return np.zeros(14, dtype=np.float32)
    c = np.asarray(coords, dtype=np.float32)
    b = np.asarray(plddt, dtype=np.float32)
    rg = float(np.sqrt(np.mean(np.sum((c - c.mean(0, keepdims=True)) ** 2, axis=1)))) / (n ** (1.0 / 3.0))
    dist = np.sqrt(np.sum((c[:, None, :] - c[None, :, :]) ** 2, axis=-1))
    sep = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    non_local, long_range = sep >= 6, sep >= 24
    c8 = float(np.sum((dist < 8.0) & non_local)) / n
    c12 = float(np.sum((dist < 12.0) & non_local)) / n
    lr = float(np.sum((dist < 12.0) & long_range)) / max(1, int(np.sum((dist < 12.0) & non_local)))
    triu_d = dist[np.triu_indices(n, k=6)]
    hist, _ = np.histogram(triu_d, bins=np.linspace(0.0, 40.0, 9), density=False)
    hist_norm = hist.astype(np.float32) / max(1, len(triu_d))
    return np.concatenate([np.array([rg, c8, c12, lr, float(b.mean()) / 100.0, float(np.mean(b >= 70.0))], dtype=np.float32), hist_norm])


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs <= bins[i + 1] if i == n_bins - 1 else probs < bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def main() -> None:
    t0 = time.perf_counter()
    repo_dir = clone_ec_bench()
    test_df = pd.read_csv(repo_dir / "data" / "test_ec.csv")
    price_df = pd.read_csv(repo_dir / "data" / "price-149.csv")

    exclude_ids = set(test_df["id"]).union(set(price_df["id"]))
    exclude_seqs = set(test_df["seq"]).union(set(price_df["seq"]))

    enz_df = stream_hf_enzymes(exclude_ids, exclude_seqs, max_samples=12000)
    non_enz_df = fetch_uniprot_non_enzymes(max_samples=500)
    print(f"Enzymes: {len(enz_df)}, Non-enzymes: {len(non_enz_df)}")

    enz_emb = embed_esm2(enz_df["seq"].tolist())
    test_emb = embed_esm2(test_df["seq"].tolist())
    price_emb = embed_esm2(price_df["seq"].tolist())

    results: dict = {
        "seed": SEED,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model": "facebook/esm2_t12_35M_UR50D",
    }

    # --- Ablation 1: Calibrated Enzyme vs Non-Enzyme Gate (C2) ---
    if len(non_enz_df) >= 50:
        neg_emb = embed_esm2(non_enz_df["seq"].tolist())
        pos_sub = enz_emb[: len(non_enz_df) * 2]
        X_gate = np.vstack([pos_sub, neg_emb])
        y_gate = np.array([1] * len(pos_sub) + [0] * len(neg_emb))
        idx = np.random.permutation(len(y_gate))
        n_tr = int(0.7 * len(idx))
        n_va = int(0.85 * len(idx))
        tr_i, va_i, te_i = idx[:n_tr], idx[n_tr:n_va], idx[n_va:]
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED).fit(X_gate[tr_i], y_gate[tr_i])
        val_logits = clf.decision_function(X_gate[va_i])
        best_t, best_nll = 1.0, float("inf")
        for t in np.linspace(0.25, 4.0, 76):
            p = np.clip(1.0 / (1.0 + np.exp(-np.clip(val_logits / t, -30, 30))), 1e-12, 1 - 1e-12)
            nll = -float(np.mean(y_gate[va_i] * np.log(p) + (1 - y_gate[va_i]) * np.log(1 - p)))
            if nll < best_nll:
                best_nll, best_t = nll, float(t)
        te_probs_uncal = 1.0 / (1.0 + np.exp(-np.clip(clf.decision_function(X_gate[te_i]), -30, 30)))
        te_probs_cal = 1.0 / (1.0 + np.exp(-np.clip(clf.decision_function(X_gate[te_i]) / best_t, -30, 30)))
        te_preds = (te_probs_cal >= 0.5).astype(int)
        tp = int(np.sum((te_preds == 1) & (y_gate[te_i] == 1)))
        fp = int(np.sum((te_preds == 1) & (y_gate[te_i] == 0)))
        results["ablation1_gating"] = {
            "n_test": len(te_i),
            "temperature": best_t,
            "auroc": float(roc_auc_score(y_gate[te_i], te_probs_cal)),
            "auprc": float(average_precision_score(y_gate[te_i], te_probs_cal)),
            "ece_uncalibrated": compute_ece(y_gate[te_i], te_probs_uncal),
            "ece_calibrated": compute_ece(y_gate[te_i], te_probs_cal),
            "brier_calibrated": float(brier_score_loss(y_gate[te_i], te_probs_cal)),
            "fdr_at_0.5": fp / (tp + fp) if (tp + fp) > 0 else 0.0,
        }

    # --- Ablation 2: Uncertainty & Selective Abstention (C4) ---
    ec_to_vecs: dict[str, list[np.ndarray]] = {}
    for vec, ecs in zip(enz_emb, enz_df["ec_number"]):
        for ec in str(ecs).split(","):
            ec_to_vecs.setdefault(ec.strip(), []).append(vec)
    ec_labels = sorted(ec_to_vecs.keys())
    centroids = np.vstack([np.mean(ec_to_vecs[ec], axis=0) for ec in ec_labels])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True).clip(min=1e-9)

    rc_out = {}
    for split_name, eval_df, eval_emb in [("test_ec", test_df, test_emb), ("price_149", price_df, price_emb)]:
        sims = eval_emb @ centroids.T
        part = np.partition(sims, -2, axis=1)
        margin = part[:, -1] - part[:, -2]
        preds = [ec_labels[i] for i in np.argmax(sims, axis=1)]
        l1_correct = np.array([
            p.split(".")[0] in {t.strip().split(".")[0] for t in str(tr).split(",")}
            for p, tr in zip(preds, eval_df["ec_number"])
        ], dtype=float)
        rc_points = []
        for q in [0.0, 0.2, 0.4, 0.6, 0.8]:
            thr = float(np.quantile(margin, q))
            mask = margin >= thr
            rc_points.append({
                "quantile": q,
                "coverage": float(np.mean(mask)),
                "l1_selective_acc": float(np.mean(l1_correct[mask])),
            })
        rc_out[split_name] = rc_points
    results["ablation2_abstention"] = rc_out

    # --- Ablation 3: Sequence vs. Structure vs. Fusion on test_ec (C5) ---
    with ThreadPoolExecutor(max_workers=16) as ex:
        struct_feats = np.vstack(list(ex.map(fetch_af_ca_features, test_df["id"].tolist())))
    has_struct = np.sum(np.abs(struct_feats), axis=1) > 0
    y_l1 = np.array([str(ec).split(",")[0].strip().split(".")[0] for ec in test_df["ec_number"]])
    valid_mask = has_struct & np.isin(y_l1, [c for c, cnt in zip(*np.unique(y_l1, return_counts=True)) if cnt >= 5])
    if int(np.sum(valid_mask)) >= 50:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        fusion_res = {}
        for mode in ("sequence", "structure", "fused"):
            if mode == "sequence":
                X_m = test_emb[valid_mask]
            elif mode == "structure":
                X_m = struct_feats[valid_mask]
            else:
                s_n = test_emb[valid_mask] / np.linalg.norm(test_emb[valid_mask], axis=1, keepdims=True).clip(min=1e-9)
                t_n = struct_feats[valid_mask] / np.linalg.norm(struct_feats[valid_mask], axis=1, keepdims=True).clip(min=1e-9)
                X_m = np.hstack([s_n, t_n])
            y_m = y_l1[valid_mask]
            f1s = []
            for tr, te in skf.split(X_m, y_m):
                sc = StandardScaler()
                probe = LogisticRegression(C=1.0, max_iter=500, random_state=SEED).fit(sc.fit_transform(X_m[tr]), y_m[tr])
                f1s.append(f1_score(y_m[te], probe.predict(sc.transform(X_m[te])), average="weighted"))
            fusion_res[mode] = {"n_samples": int(np.sum(valid_mask)), "cv5_l1_wf1_mean": float(np.mean(f1s)), "cv5_l1_wf1_std": float(np.std(f1s))}
        results["ablation3_seq_struct_fusion"] = fusion_res

    # --- Ablation 4: PET-Hydrolase Panel Screening (Phase E) ---
    pet_panel = [
        ("A0A0K8P6T7", "IsPETase", 1),
        ("G9BY57", "LCC", 1),
        ("Q6A0I4", "TfCut2", 1),
        ("E5BBQ3", "Thc_Cut1", 1),
        ("P00590", "Lipase_ctrl", 0),
        ("P22088", "Esterase_ctrl", 0),
    ]
    pet_rows = []
    for uid, name, label in pet_panel:
        try:
            with urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{uid}.fasta", timeout=10) as r:
                seq = "".join(r.read().decode("utf-8").splitlines()[1:]).strip()
        except Exception:
            seq = ""
        gxsxg = bool(re.search(r"G[A-Z]S[A-Z]G", seq))
        pet_rows.append({"id": uid, "name": name, "is_pet_active": label, "seq_len": len(seq), "has_gxsxg": gxsxg})
    results["ablation4_pet_panel"] = pet_rows

    results["total_runtime_sec"] = round(time.perf_counter() - t0, 2)
    (WORK_DIR / "kaggle_extensions_registry.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
