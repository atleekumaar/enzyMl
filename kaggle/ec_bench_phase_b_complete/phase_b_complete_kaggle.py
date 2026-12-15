"""Phase B Completion on Kaggle T4 GPU:
1. Fast Sequence Homology Baseline (k-mer TF-IDF + top-k similarity)
2. Frozen ESM-2 Centroid vs. Contrastive (SupCon-style) Projection Head on ESM-2
3. Task 2/3 RDKit Reaction Similarity using ECReact on bundled EC-Bench results
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import MultiLabelBinarizer

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/ec_phase_b_complete")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def clone_ec_bench() -> Path:
    repo_dir = TMP_DIR / "EC-Bench"
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/dsaeedeh/EC-Bench.git", str(repo_dir)],
            check=True,
        )
    return repo_dir


def stream_hf_enzymes(exclude_ids: set[str], exclude_seqs: set[str], max_samples: int = 25000) -> pd.DataFrame:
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


def truncate_ec_set(cell_value: object, level: int) -> list[str]:
    tokens = []
    for item in str(cell_value).lstrip().split(","):
        ec = item.strip()
        if ec:
            tokens.append(".".join(ec.split(".")[:level]))
    return sorted(set(tokens))


def eval_ec_bench(df_true: pd.Series, df_pred: pd.Series) -> list[dict]:
    out = []
    for level in (1, 2, 3, 4):
        pred_lists = [truncate_ec_set(v, level) for v in df_pred]
        true_lists = [truncate_ec_set(v, level) for v in df_true]
        all_classes = sorted({x for row in pred_lists + true_lists for x in row if x != "-"})
        mlb = MultiLabelBinarizer(classes=all_classes)
        mlb.fit([all_classes])
        y_pred = mlb.transform([[x for x in r if x != "-"] for r in pred_lists])
        y_true = mlb.transform([[x for x in r if x != "-"] for r in true_lists])
        out.append({
            "level": level,
            "wf1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        })
    return out


def run_kmer_homology(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> list[str]:
    """Fast 3-mer TF-IDF sequence homology 1-NN baseline."""
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), lowercase=False, dtype=np.float32)
    X_tr = vec.fit_transform(train_df["seq"].tolist())
    X_ev = vec.transform(eval_df["seq"].tolist())
    sims = (X_ev @ X_tr.T).toarray()
    best_idx = np.argmax(sims, axis=1)
    train_ecs = train_df["ec_number"].tolist()
    return [train_ecs[i] for i in best_idx]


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
            pooled = F.normalize(pooled, p=2, dim=-1)
            embs[b_idx] = pooled.cpu().numpy()
    return embs


class ContrastiveProjHead(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int = 512, out_dim: int = 128, n_classes: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, out_dim),
        )
        self.proto = nn.Linear(out_dim, n_classes, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = F.normalize(self.net(x), p=2, dim=-1)
        w = F.normalize(self.proto.weight, p=2, dim=-1)
        logits = 16.0 * (z @ w.T)  # Cosine-margin temperature-scaled logits
        return z, logits


def train_contrastive_head(
    train_emb: np.ndarray,
    train_ecs: list[str],
    epochs: int = 15,
    batch_size: int = 256,
) -> tuple[ContrastiveProjHead, list[str], np.ndarray]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    primary_ecs = [str(ec).split(",")[0].strip() for ec in train_ecs]
    ec_labels = sorted(set(primary_ecs))
    ec_to_idx = {ec: i for i, ec in enumerate(ec_labels)}
    y_idx = torch.tensor([ec_to_idx[ec] for ec in primary_ecs], dtype=torch.long)

    X_t = torch.tensor(train_emb, dtype=torch.float32)
    model = ContrastiveProjHead(train_emb.shape[1], n_classes=len(ec_labels)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    model.train()
    n = len(X_t)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = X_t[idx].to(device), y_idx[idx].to(device)
            _, logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        z_all = []
        for i in range(0, n, 1024):
            z, _ = model(X_t[i : i + 1024].to(device))
            z_all.append(z.cpu().numpy())
        z_train = np.vstack(z_all)

    ec_to_vecs: dict[str, list[np.ndarray]] = {}
    for vec, ec in zip(z_train, primary_ecs):
        ec_to_vecs.setdefault(ec, []).append(vec)
    centroids = np.vstack([np.mean(ec_to_vecs[ec], axis=0) for ec in ec_labels])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True).clip(min=1e-9)
    return model, ec_labels, centroids


def compute_rdkit_reaction_similarity(repo_dir: Path) -> dict:
    """Install RDKit if needed and compute Reaction Similarity on ECReact for test_100 & test_30."""
    try:
        from rdkit import DataStructs
        from rdkit.Chem import rdChemReactions
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
        from rdkit import DataStructs
        from rdkit.Chem import rdChemReactions

    ecreact_url = "https://raw.githubusercontent.com/rxn4chemistry/ecreact/main/data/ecreact-1.0.csv"
    try:
        ecreact = pd.read_csv(ecreact_url)
    except Exception as exc:
        return {"status": f"ecreact_fetch_failed: {exc}"}

    ec_col = next((c for c in ecreact.columns if "ec" in c.lower()), None)
    rxn_col = next((c for c in ecreact.columns if "rxn" in c.lower() or "smiles" in c.lower()), None)
    if not ec_col or not rxn_col:
        return {"status": f"unexpected_columns: {list(ecreact.columns)}"}

    ec2fp = {}
    for ec, rxn_s in zip(ecreact[ec_col].astype(str), ecreact[rxn_col].astype(str)):
        ec = ec.strip()
        if ec in ec2fp:
            continue
        try:
            clean_rxn = rxn_s.split("|")[0]
            rxn = rdChemReactions.ReactionFromSmarts(clean_rxn, useSmiles=True)
            if rxn is not None:
                ec2fp[ec] = rdChemReactions.CreateStructuralFingerprintForReaction(rxn)
        except Exception:
            continue

    out = {"n_ecreact_fps": len(ec2fp)}
    for split in ("test_100", "test_30"):
        fname = f"results_{split}_go_3.csv"
        df = pd.read_csv(repo_dir / "data" / fname)
        ignore = {"id", "ec_number", "species", "seq"}
        model_cols = [c for c in df.columns if c not in ignore]
        split_res = {}
        for col in model_cols:
            sims = []
            for true_s, pred_s in zip(df["ec_number"].astype(str), df[col].astype(str)):
                t_ecs = [x.strip() for x in true_s.split(",") if x.strip() in ec2fp]
                p_ecs = [x.strip() for x in pred_s.split(",") if x.strip() in ec2fp]
                if t_ecs and p_ecs:
                    pair_sims = [DataStructs.TanimotoSimilarity(ec2fp[t], ec2fp[p]) for t in t_ecs for p in p_ecs]
                    sims.append(float(np.mean(pair_sims)))
            cov = len(sims) / len(df)
            mean_sim = float(np.mean(sims)) if sims else 0.0
            split_res[col] = {
                "ecreact_coverage": round(cov, 4),
                "mean_reaction_sim": round(mean_sim, 4),
                "weighted_reaction_sim": round(mean_sim * cov, 4),
            }
        out[split] = split_res
    return out


def main() -> None:
    t0 = time.perf_counter()
    repo_dir = clone_ec_bench()
    test_df = pd.read_csv(repo_dir / "data" / "test_ec.csv")
    price_df = pd.read_csv(repo_dir / "data" / "price-149.csv")

    exclude_ids = set(test_df["id"]).union(set(price_df["id"]))
    exclude_seqs = set(test_df["seq"]).union(set(price_df["seq"]))
    train_df = stream_hf_enzymes(exclude_ids, exclude_seqs, max_samples=25000)

    train_emb = embed_esm2(train_df["seq"].tolist())
    test_emb = embed_esm2(test_df["seq"].tolist())
    price_emb = embed_esm2(price_df["seq"].tolist())

    # 1. K-mer Homology Baseline
    kmer_test_preds = run_kmer_homology(train_df, test_df)
    kmer_price_preds = run_kmer_homology(train_df, price_df)

    # 2. Contrastive Projection Head (CLEAN-style) on ESM-2
    proj_model, ec_labels, centroids = train_contrastive_head(train_emb, train_df["ec_number"].tolist())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        z_test, _ = proj_model(torch.tensor(test_emb, dtype=torch.float32).to(device))
        z_price, _ = proj_model(torch.tensor(price_emb, dtype=torch.float32).to(device))
        sup_test_preds = [ec_labels[i] for i in np.argmax(z_test.cpu().numpy() @ centroids.T, axis=1)]
        sup_price_preds = [ec_labels[i] for i in np.argmax(z_price.cpu().numpy() @ centroids.T, axis=1)]

    # 3. RDKit Reaction Similarity
    rxn_sim = compute_rdkit_reaction_similarity(repo_dir)

    registry = {
        "seed": SEED,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_size": len(train_df),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "baselines": {
            "kmer_homology": {
                "test_ec": eval_ec_bench(test_df["ec_number"], pd.Series(kmer_test_preds)),
                "price_149": eval_ec_bench(price_df["ec_number"], pd.Series(kmer_price_preds)),
            },
            "esm2_supcon_proj": {
                "test_ec": eval_ec_bench(test_df["ec_number"], pd.Series(sup_test_preds)),
                "price_149": eval_ec_bench(price_df["ec_number"], pd.Series(sup_price_preds)),
            },
        },
        "rdkit_reaction_similarity": rxn_sim,
    }
    (WORK_DIR / "phase_b_complete_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(json.dumps(registry["baselines"], indent=2))


if __name__ == "__main__":
    main()
