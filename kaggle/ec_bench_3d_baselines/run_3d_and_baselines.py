"""True 3D ESMFold Geometry + Neural Cross-Attention (DLKcat/CatPred-style) & UniKP-Tree Baselines (Kaggle T4 GPU).

1. Loads facebook/esmfold_v1 FIRST on T4 GPU (clean VRAM) to fold petadex unique sequences (<= 450 aa)
   and cache true 3D CA geometry + catalytic local packing features.
2. Frees ESMFold, extracts ESM-2 650M global + GxSxG catalytic-window embeddings + RDKit Morgan/PhysChem.
3. Benchmarks 5 models across Enzyme-GroupKFold, 70% ID, and 30% ID splits:
   - Ridge
   - UniKP-Style Tree Ensemble (ExtraTrees + HistGradientBoosting)
   - DLKcat/CatPred-Style Cross-Attention Network (MultiheadAttention over Seq-Chunks x Sub-Tokens)
   - CrossModalMLP (Seq + Sub)
   - 3D-Aware CrossModalMLP (Seq + Catalytic + True ESMFold 3D + Sub)
"""

from __future__ import annotations

import gc
import json
import re
import subprocess
import time
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import load_dataset
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer, EsmForProteinFolding

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

WORK_DIR = Path("/kaggle/working")
GXSXG_RE = re.compile(r"G[A-Z]S[A-Z]G")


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


def cluster_sequences(seqs: list[str], threshold: float) -> dict[str, int]:
    reps: list[str] = []
    seq_to_cluster: dict[str, int] = {}
    for s in sorted(set(seqs), key=len, reverse=True):
        assigned = -1
        for cid, rep in enumerate(reps):
            if min(len(s), len(rep)) / max(1, max(len(s), len(rep))) < threshold:
                continue
            if SequenceMatcher(None, s[:450], rep[:450]).ratio() >= threshold:
                assigned = cid
                break
        if assigned == -1:
            assigned = len(reps)
            reps.append(s)
        seq_to_cluster[s] = assigned
    return seq_to_cluster


def extract_3d_ca_features(ca_coords: np.ndarray, plddt: np.ndarray, cat_idx: int | None) -> np.ndarray:
    n = len(ca_coords)
    if n < 10:
        return np.zeros(12, dtype=np.float32)
    centroid = ca_coords.mean(axis=0, keepdims=True)
    rg_norm = float(np.sqrt(np.mean(np.sum((ca_coords - centroid) ** 2, axis=1)))) / (n ** (1.0 / 3.0))
    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    idx = np.arange(n)
    sep = np.abs(idx[:, None] - idx[None, :])
    c8 = float(np.sum((dist < 8.0) & (sep >= 6))) / n
    c12 = float(np.sum((dist < 12.0) & (sep >= 6))) / n
    lr = float(np.sum((dist < 12.0) & (sep >= 24))) / max(1, int(np.sum((dist < 12.0) & (sep >= 6))))
    mean_plddt = float(np.mean(plddt))
    triu_d = dist[np.triu_indices(n, k=6)]
    hist, _ = np.histogram(triu_d, bins=np.linspace(0.0, 40.0, 5), density=False)
    hist = (hist / max(1, hist.sum())).astype(np.float32)
    if cat_idx is not None and 0 <= cat_idx < n:
        cat_plddt = float(plddt[cat_idx])
        cat_n10 = float(np.sum(dist[cat_idx] < 10.0)) / 25.0
        cat_n14 = float(np.sum(dist[cat_idx] < 14.0)) / 50.0
    else:
        cat_plddt, cat_n10, cat_n14 = mean_plddt, c8, c12
    return np.concatenate([
        np.array([rg_norm, c8, c12, lr, mean_plddt, cat_plddt, cat_n10, cat_n14], dtype=np.float32),
        hist,
    ])


class CrossAttentionKineticsNet(nn.Module):
    """DLKcat / CatPred-style cross-attention between protein tokens and substrate tokens."""
    def __init__(self, seq_dim: int, sub_dim: int, d_model: int = 64) -> None:
        super().__init__()
        self.seq_tok = nn.Linear(seq_dim, d_model * 4)
        self.sub_tok = nn.Linear(sub_dim, d_model * 4)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, dropout=0.2, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model * 2, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, xs: torch.Tensor, xsub: torch.Tensor) -> torch.Tensor:
        b = xs.shape[0]
        q = self.seq_tok(xs).view(b, 4, -1)
        kv = self.sub_tok(xsub).view(b, 4, -1)
        out, _ = self.attn(q, kv, kv)
        pooled = torch.cat([self.norm(q + out).mean(dim=1), kv.mean(dim=1)], dim=-1)
        return self.head(pooled).squeeze(-1)


class CrossModalSeqMLP(nn.Module):
    def __init__(self, seq_dim: int, sub_dim: int) -> None:
        super().__init__()
        self.seq_proj = nn.Sequential(nn.Linear(seq_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.30))
        self.sub_proj = nn.Sequential(nn.Linear(sub_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.20))
        self.head = nn.Sequential(nn.Linear(192, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, xs: torch.Tensor, xsub: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.seq_proj(xs), self.sub_proj(xsub)], dim=-1)).squeeze(-1)


class CrossModal3DMLP(nn.Module):
    def __init__(self, seq_dim: int, struct_dim: int, sub_dim: int) -> None:
        super().__init__()
        self.seq_proj = nn.Sequential(nn.Linear(seq_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.30))
        self.str_proj = nn.Sequential(nn.Linear(struct_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.15))
        self.sub_proj = nn.Sequential(nn.Linear(sub_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.20))
        self.head = nn.Sequential(nn.Linear(224, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, xs: torch.Tensor, x3d: torch.Tensor, xsub: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.seq_proj(xs), self.str_proj(x3d), self.sub_proj(xsub)], dim=-1)).squeeze(-1)


def train_pytorch_reg(model: nn.Module, inputs_tr: list[torch.Tensor], y_tr: torch.Tensor, inputs_te: list[torch.Tensor], epochs: int = 130) -> np.ndarray:
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(*inputs_tr), y_tr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(*inputs_te).cpu().numpy()


def eval_split(X_seq: np.ndarray, X_cat: np.ndarray, X_3d: np.ndarray, X_sub: np.ndarray, y: np.ndarray, groups: np.ndarray, device: str) -> dict:
    gkf = GroupKFold(n_splits=5)
    oof_ridge = np.zeros_like(y)
    oof_unikp = np.zeros_like(y)
    oof_xattn = np.zeros_like(y)
    oof_mlp_seq = np.zeros_like(y)
    oof_mlp_3d = np.zeros_like(y)

    X_seq_cat = np.hstack([X_seq, X_cat])
    for fold, (tr, te) in enumerate(gkf.split(X_seq, y, groups)):
        torch.manual_seed(SEED + fold)
        Xs_tr, Xs_te = StandardScaler().fit(X_seq[tr]).transform(X_seq[tr]), StandardScaler().fit(X_seq[tr]).transform(X_seq[te])
        Xsc_fit = StandardScaler().fit(X_seq_cat[tr])
        Xsc_tr, Xsc_te = Xsc_fit.transform(X_seq_cat[tr]), Xsc_fit.transform(X_seq_cat[te])
        X3_fit = StandardScaler().fit(X_3d[tr])
        X3_tr, X3_te = X3_fit.transform(X_3d[tr]), X3_fit.transform(X_3d[te])
        Xsub_fit = StandardScaler().fit(X_sub[tr])
        Xsub_tr, Xsub_te = Xsub_fit.transform(X_sub[tr]), Xsub_fit.transform(X_sub[te])

        oof_ridge[te] = Ridge(alpha=25.0).fit(np.hstack([Xs_tr, Xsub_tr]), y[tr]).predict(np.hstack([Xs_te, Xsub_te]))

        et = ExtraTreesRegressor(n_estimators=200, max_features="sqrt", random_state=SEED + fold, n_jobs=-1)
        hgb = HistGradientBoostingRegressor(max_iter=150, max_depth=5, learning_rate=0.05, random_state=SEED + fold)
        X_t_tr, X_t_te = np.hstack([Xs_tr, Xsub_tr]), np.hstack([Xs_te, Xsub_te])
        oof_unikp[te] = 0.5 * et.fit(X_t_tr, y[tr]).predict(X_t_te) + 0.5 * hgb.fit(X_t_tr, y[tr]).predict(X_t_te)

        t_xs = torch.tensor(Xs_tr, dtype=torch.float32, device=device)
        t_xs_te = torch.tensor(Xs_te, dtype=torch.float32, device=device)
        t_xsc = torch.tensor(Xsc_tr, dtype=torch.float32, device=device)
        t_xsc_te = torch.tensor(Xsc_te, dtype=torch.float32, device=device)
        t_x3 = torch.tensor(X3_tr, dtype=torch.float32, device=device)
        t_x3_te = torch.tensor(X3_te, dtype=torch.float32, device=device)
        t_sub = torch.tensor(Xsub_tr, dtype=torch.float32, device=device)
        t_sub_te = torch.tensor(Xsub_te, dtype=torch.float32, device=device)
        t_y = torch.tensor(y[tr], dtype=torch.float32, device=device)

        oof_xattn[te] = train_pytorch_reg(CrossAttentionKineticsNet(Xs_tr.shape[1], Xsub_tr.shape[1]).to(device), [t_xs, t_sub], t_y, [t_xs_te, t_sub_te])
        oof_mlp_seq[te] = train_pytorch_reg(CrossModalSeqMLP(Xs_tr.shape[1], Xsub_tr.shape[1]).to(device), [t_xs, t_sub], t_y, [t_xs_te, t_sub_te])
        oof_mlp_3d[te] = train_pytorch_reg(CrossModal3DMLP(Xsc_tr.shape[1], X3_tr.shape[1], Xsub_tr.shape[1]).to(device), [t_xsc, t_x3, t_sub], t_y, [t_xsc_te, t_x3_te, t_sub_te])

    return {
        "n_clusters": int(len(np.unique(groups))),
        "ridge": bootstrap_rho(y, oof_ridge),
        "unikp_tree_ensemble": bootstrap_rho(y, oof_unikp),
        "dlkcat_cross_attention": bootstrap_rho(y, oof_xattn),
        "cross_modal_mlp_seq": bootstrap_rho(y, oof_mlp_seq),
        "cross_modal_mlp_3d_true": bootstrap_rho(y, oof_mlp_3d),
    }


def main() -> None:
    t0 = time.perf_counter()
    subprocess.run(["pip", "install", "-q", "rdkit"], check=False)
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors

    ds = load_dataset("petadex/petai-labels-kinetics", "source_table", split="train", streaming=True)
    rows = []
    for item in ds:
        seq = str(item.get("AA_SEQ") or "").strip()
        smiles = str(item.get("Substrate_SMILES") or "").strip()
        kcat_km = pd.to_numeric(item.get("Kcat/Km_(/s/M)"), errors="coerce")
        enz = str(item.get("Enzyme") or "unknown").strip()
        if not seq or seq == "None" or pd.isna(kcat_km) or kcat_km <= 0:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        fp = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=256), dtype=np.float32)
        physchem = np.array([
            Descriptors.MolWt(mol) / 500.0,
            Descriptors.MolLogP(mol) / 5.0,
            Descriptors.TPSA(mol) / 150.0,
            Descriptors.NumHDonors(mol) / 5.0,
            Descriptors.NumHAcceptors(mol) / 10.0,
            Descriptors.NumRotatableBonds(mol) / 10.0,
            Descriptors.NumAromaticRings(mol) / 4.0,
        ], dtype=np.float32)
        rows.append({"enzyme": enz, "seq": seq, "log10_kcat_km": float(np.log10(kcat_km)), "fp": fp, "physchem": physchem})

    df = pd.DataFrame(rows)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    unique_seqs = df["seq"].unique().tolist()

    # 1. Load ESMFold FIRST (clean GPU memory) with 1200s folding budget
    fold_tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    fold_mdl = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
    if device == "cuda":
        fold_mdl = fold_mdl.half().to(device)
    fold_mdl.eval()
    if hasattr(fold_mdl, "esm"):
        fold_mdl.esm = fold_mdl.esm.float()
    if hasattr(fold_mdl.trunk, "set_chunk_size"):
        fold_mdl.trunk.set_chunk_size(128)

    struct_cache = {}
    n_folded = 0
    for s in unique_seqs:
        if len(s) > 450 or (time.perf_counter() - t0) > 1200:
            struct_cache[s] = np.zeros(12, dtype=np.float32)
            continue
        m = GXSXG_RE.search(s)
        cat_idx = (m.start() + 2) if m else None
        try:
            with torch.no_grad():
                inputs = fold_tok([s], return_tensors="pt", add_special_tokens=False).to(device)
                f_out = fold_mdl(**inputs)
                ca = f_out.positions[-1, 0, :, 1, :].float().cpu().numpy()
                plddt = f_out.plddt[0, :, 1].float().cpu().numpy()
                struct_cache[s] = extract_3d_ca_features(ca, plddt, cat_idx)
                n_folded += 1
        except Exception:
            struct_cache[s] = np.zeros(12, dtype=np.float32)

    del fold_mdl, fold_tok
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load ESM-2 650M embeddings
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    mdl = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    global_cache, cat_cache = {}, {}
    with torch.no_grad():
        for s in unique_seqs:
            t = tok(s[:1022], return_tensors="pt", truncation=True, max_length=1024).to(device)
            out = mdl(**t).last_hidden_state.float()[0]
            mask = t["attention_mask"][0].float().unsqueeze(-1)
            g_vec = (out * mask).sum(dim=0) / mask.sum().clamp(min=1e-9)
            global_cache[s] = torch.nn.functional.normalize(g_vec, p=2, dim=-1).cpu().numpy()
            m = GXSXG_RE.search(s[:1020])
            if m:
                c_pos = m.start() + 3
                c_vec = out[max(1, c_pos - 8):min(out.shape[0] - 1, c_pos + 9)].mean(dim=0)
            else:
                c_vec = g_vec
            cat_cache[s] = torch.nn.functional.normalize(c_vec, p=2, dim=-1).cpu().numpy()

    X_seq = np.vstack([global_cache[s] for s in df["seq"]])
    X_cat = np.vstack([cat_cache[s] for s in df["seq"]])
    X_3d = np.vstack([struct_cache[s] for s in df["seq"]])
    X_sub = np.hstack([np.vstack(df["fp"].tolist()), np.vstack(df["physchem"].tolist())])
    y = df["log10_kcat_km"].to_numpy(dtype=np.float32)

    g_enz = df["enzyme"].to_numpy()
    c70 = cluster_sequences(df["seq"].tolist(), 0.70)
    c30 = cluster_sequences(df["seq"].tolist(), 0.30)
    g70 = np.array([c70[s] for s in df["seq"]])
    g30 = np.array([c30[s] for s in df["seq"]])

    out = {
        "seed": SEED,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_rows": int(len(df)),
        "n_unique_seqs": int(len(unique_seqs)),
        "n_esmfold_3d_folded": int(n_folded),
        "enzyme_group_cv": eval_split(X_seq, X_cat, X_3d, X_sub, y, g_enz, device),
        "id70_cv": eval_split(X_seq, X_cat, X_3d, X_sub, y, g70, device),
        "id30_cv": eval_split(X_seq, X_cat, X_3d, X_sub, y, g30, device),
    }
    (WORK_DIR / "true_3d_and_baselines_registry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
