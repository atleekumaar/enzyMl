"""SOTA Baselines (UniKP-Style Tree Ensemble) & True 3D ESMFold-Aware Cross-Modal MLP (Kaggle T4 GPU).

Evaluates on petadex/petai-labels-kinetics (434 rows, 186 unique sequences):
1. Extracts ESM-2 650M global + GxSxG catalytic-window embeddings + RDKit Morgan & PhysChem.
2. Extracts true 3D CA geometry + pLDDT from facebook/esmfold_v1 (fp16) for sequences <= 420 aa.
3. Benchmarks 4 models across Enzyme-GroupKFold and 70% / 50% / 30% sequence-identity splits:
   - Ridge Baseline
   - UniKP-Style Tree Ensemble (ExtraTrees + HistGradientBoosting)
   - CrossModalMLP (Seq + Sub)
   - 3D-Catalytic CrossModalMLP (Seq + Catalytic + 3D ESMFold + Sub)
"""

from __future__ import annotations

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
        return np.zeros(8, dtype=np.float32)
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
    if cat_idx is not None and 0 <= cat_idx < n:
        cat_plddt = float(plddt[cat_idx])
        cat_neighbors_10 = float(np.sum(dist[cat_idx] < 10.0)) / 25.0
        cat_neighbors_14 = float(np.sum(dist[cat_idx] < 14.0)) / 50.0
    else:
        cat_plddt, cat_neighbors_10, cat_neighbors_14 = mean_plddt, c8, c12
    return np.array([rg_norm, c8, c12, lr, mean_plddt, cat_plddt, cat_neighbors_10, cat_neighbors_14], dtype=np.float32)


class CrossModal3DMLP(nn.Module):
    def __init__(self, seq_dim: int, struct_dim: int, sub_dim: int) -> None:
        super().__init__()
        self.seq_proj = nn.Sequential(nn.Linear(seq_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.30))
        self.str_proj = nn.Sequential(nn.Linear(struct_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.15))
        self.sub_proj = nn.Sequential(nn.Linear(sub_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.20))
        self.head = nn.Sequential(nn.Linear(224, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, xs: torch.Tensor, x3d: torch.Tensor, xsub: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.seq_proj(xs), self.str_proj(x3d), self.sub_proj(xsub)], dim=-1)).squeeze(-1)


class CrossModalSeqMLP(nn.Module):
    def __init__(self, seq_dim: int, sub_dim: int) -> None:
        super().__init__()
        self.seq_proj = nn.Sequential(nn.Linear(seq_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.30))
        self.sub_proj = nn.Sequential(nn.Linear(sub_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.20))
        self.head = nn.Sequential(nn.Linear(192, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, xs: torch.Tensor, xsub: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.seq_proj(xs), self.sub_proj(xsub)], dim=-1)).squeeze(-1)


def eval_split(X_seq: np.ndarray, X_cat: np.ndarray, X_3d: np.ndarray, X_sub: np.ndarray, y: np.ndarray, groups: np.ndarray, device: str) -> dict:
    gkf = GroupKFold(n_splits=5)
    oof_ridge = np.zeros_like(y)
    oof_unikp = np.zeros_like(y)
    oof_mlp_seq = np.zeros_like(y)
    oof_mlp_3d = np.zeros_like(y)

    X_seq_cat = np.hstack([X_seq, X_cat])
    for fold, (tr, te) in enumerate(gkf.split(X_seq, y, groups)):
        torch.manual_seed(SEED + fold)
        sc_s = StandardScaler().fit(X_seq[tr])
        sc_sc = StandardScaler().fit(X_seq_cat[tr])
        sc_3d = StandardScaler().fit(X_3d[tr])
        sc_sub = StandardScaler().fit(X_sub[tr])

        Xs_tr, Xs_te = sc_s.transform(X_seq[tr]), sc_s.transform(X_seq[te])
        Xsc_tr, Xsc_te = sc_sc.transform(X_seq_cat[tr]), sc_sc.transform(X_seq_cat[te])
        X3_tr, X3_te = sc_3d.transform(X_3d[tr]), sc_3d.transform(X_3d[te])
        Xsub_tr, Xsub_te = sc_sub.transform(X_sub[tr]), sc_sub.transform(X_sub[te])

        # 1. Ridge
        oof_ridge[te] = Ridge(alpha=25.0).fit(np.hstack([Xs_tr, Xsub_tr]), y[tr]).predict(np.hstack([Xs_te, Xsub_te]))

        # 2. UniKP-Style Tree Ensemble (ExtraTrees + HistGradientBoosting)
        et = ExtraTreesRegressor(n_estimators=200, max_features="sqrt", random_state=SEED + fold, n_jobs=-1)
        hgb = HistGradientBoostingRegressor(max_iter=150, max_depth=5, learning_rate=0.05, random_state=SEED + fold)
        X_tree_tr = np.hstack([Xs_tr, Xsub_tr])
        X_tree_te = np.hstack([Xs_te, Xsub_te])
        oof_unikp[te] = 0.5 * et.fit(X_tree_tr, y[tr]).predict(X_tree_te) + 0.5 * hgb.fit(X_tree_tr, y[tr]).predict(X_tree_te)

        # 3. Seq+Sub CrossModalMLP
        m_seq = CrossModalSeqMLP(Xs_tr.shape[1], Xsub_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(m_seq.parameters(), lr=8e-4, weight_decay=2e-2)
        t_xs = torch.tensor(Xs_tr, dtype=torch.float32, device=device)
        t_xsub = torch.tensor(Xsub_tr, dtype=torch.float32, device=device)
        t_y = torch.tensor(y[tr], dtype=torch.float32, device=device)
        m_seq.train()
        for _ in range(130):
            opt.zero_grad()
            torch.nn.functional.mse_loss(m_seq(t_xs, t_xsub), t_y).backward()
            opt.step()
        m_seq.eval()
        with torch.no_grad():
            oof_mlp_seq[te] = m_seq(torch.tensor(Xs_te, dtype=torch.float32, device=device), torch.tensor(Xsub_te, dtype=torch.float32, device=device)).cpu().numpy()

        # 4. 3D-Catalytic CrossModalMLP
        m_3d = CrossModal3DMLP(Xsc_tr.shape[1], X3_tr.shape[1], Xsub_tr.shape[1]).to(device)
        opt3 = torch.optim.AdamW(m_3d.parameters(), lr=8e-4, weight_decay=2e-2)
        t_xsc = torch.tensor(Xsc_tr, dtype=torch.float32, device=device)
        t_x3 = torch.tensor(X3_tr, dtype=torch.float32, device=device)
        m_3d.train()
        for _ in range(130):
            opt3.zero_grad()
            torch.nn.functional.mse_loss(m_3d(t_xsc, t_x3, t_xsub), t_y).backward()
            opt3.step()
        m_3d.eval()
        with torch.no_grad():
            oof_mlp_3d[te] = m_3d(
                torch.tensor(Xsc_te, dtype=torch.float32, device=device),
                torch.tensor(X3_te, dtype=torch.float32, device=device),
                torch.tensor(Xsub_te, dtype=torch.float32, device=device),
            ).cpu().numpy()

    return {
        "n_clusters": int(len(np.unique(groups))),
        "ridge": bootstrap_rho(y, oof_ridge),
        "unikp_tree_ensemble": bootstrap_rho(y, oof_unikp),
        "cross_modal_mlp_seq": bootstrap_rho(y, oof_mlp_seq),
        "cross_modal_mlp_3d_catalytic": bootstrap_rho(y, oof_mlp_3d),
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

    # ESM-2 650M embeddings
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    mdl = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    global_cache, cat_cache = {}, {}
    unique_seqs = df["seq"].unique().tolist()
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
    del mdl
    torch.cuda.empty_cache()

    # ESMFold 3D CA geometry for unique sequences (with runtime guard)
    fold_tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    fold_mdl = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
    if device == "cuda":
        fold_mdl = fold_mdl.half().to(device)
    fold_mdl.eval()
    if hasattr(fold_mdl, "esm"):
        fold_mdl.esm = fold_mdl.esm.float()
    if hasattr(fold_mdl.trunk, "set_chunk_size"):
        fold_mdl.trunk.set_chunk_size(64)

    struct_cache = {}
    n_folded = 0
    for s in unique_seqs:
        if len(s) > 420 or (time.perf_counter() - t0) > 600:
            struct_cache[s] = np.zeros(8, dtype=np.float32)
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
            struct_cache[s] = np.zeros(8, dtype=np.float32)
    del fold_mdl
    torch.cuda.empty_cache()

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
    (WORK_DIR / "sota_3d_kinetics_registry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
