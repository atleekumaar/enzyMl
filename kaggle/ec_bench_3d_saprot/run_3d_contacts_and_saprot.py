"""True 3D Contact-Map Features (186/186 Seqs) & Pretrained SaProt 650M Baseline (Kaggle T4 GPU).

1. Extracts 8D 3D structural contact-map features for 100% (186/186) of petadex unique sequences
   using ESM-2 650M's trained contact_head (predict_contacts) + GxSxG catalytic 3D neighborhood.
2. Extracts off-the-shelf pretrained westlake-repl/SaProt_650M_AF2 embeddings (official HuggingFace checkpoint).
3. Benchmarks across Enzyme-GroupKFold (208), 70% ID (107), and 30% ID (89) splits:
   - Ridge (ESM-2 + Morgan)
   - UniKP-Style Tree Ensemble (ET + HGB)
   - DLKcat-Style Cross-Attention
   - Pretrained SaProt-650M + Morgan MLP
   - 3D-Contact + Catalytic ESM-2 CrossModalMLP
   - Fused (ESM-2 + 3D Contacts + SaProt + Morgan) MLP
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
from transformers import AutoModel, AutoTokenizer, EsmForMaskedLM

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


def extract_contact_features(cmap: np.ndarray, cat_idx: int | None) -> np.ndarray:
    """Extract 8D 3D structural contact-map features from (L, L) ESM-2 contact probabilities."""
    n = cmap.shape[0]
    if n < 10:
        return np.zeros(8, dtype=np.float32)
    idx = np.arange(n)
    sep = np.abs(idx[:, None] - idx[None, :])
    m6 = sep >= 6
    m24 = sep >= 24
    mean_c6 = float(cmap[m6].mean()) if np.any(m6) else 0.0
    lr_mean = float(cmap[m24].mean()) if np.any(m24) else 0.0
    dens_50 = float((cmap[m6] > 0.5).sum()) / n
    dens_20 = float((cmap[m6] > 0.2).sum()) / n
    if cat_idx is not None and 0 <= cat_idx < n:
        row = cmap[cat_idx]
        lr_mask = np.abs(idx - cat_idx) >= 12
        cat_lr_30 = float((row[lr_mask] > 0.3).sum()) / 15.0 if np.any(lr_mask) else 0.0
        cat_lr_50 = float((row[lr_mask] > 0.5).sum()) / 10.0 if np.any(lr_mask) else 0.0
        cat_max_lr = float(row[lr_mask].max()) if np.any(lr_mask) else 0.0
        cat_mean = float(row[lr_mask].mean()) if np.any(lr_mask) else 0.0
    else:
        cat_lr_30, cat_lr_50, cat_max_lr, cat_mean = dens_20, dens_50, lr_mean, mean_c6
    return np.array([mean_c6, lr_mean, dens_50, dens_20, cat_lr_30, cat_lr_50, cat_max_lr, cat_mean], dtype=np.float32)


class CrossModalNet(nn.Module):
    def __init__(self, seq_dim: int, sub_dim: int, extra_dim: int = 0) -> None:
        super().__init__()
        self.seq_proj = nn.Sequential(nn.Linear(seq_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.30))
        self.sub_proj = nn.Sequential(nn.Linear(sub_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.20))
        self.extra_dim = extra_dim
        in_h = 192 + (32 if extra_dim > 0 else 0)
        if extra_dim > 0:
            self.ext_proj = nn.Sequential(nn.Linear(extra_dim, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.15))
        self.head = nn.Sequential(nn.Linear(in_h, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, xs: torch.Tensor, xsub: torch.Tensor, xext: torch.Tensor | None = None) -> torch.Tensor:
        parts = [self.seq_proj(xs), self.sub_proj(xsub)]
        if self.extra_dim > 0 and xext is not None:
            parts.append(self.ext_proj(xext))
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)


class CrossAttentionKineticsNet(nn.Module):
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
        return self.head(torch.cat([self.norm(q + out).mean(dim=1), kv.mean(dim=1)], dim=-1)).squeeze(-1)


def train_reg(model: nn.Module, tr_args: list[torch.Tensor], y_tr: torch.Tensor, te_args: list[torch.Tensor], epochs: int = 130) -> np.ndarray:
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-2)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        torch.nn.functional.mse_loss(model(*tr_args), y_tr).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(*te_args).cpu().numpy()


def eval_all(X_esm: np.ndarray, X_cat: np.ndarray, X_cmap: np.ndarray, X_saprot: np.ndarray, X_sub: np.ndarray, y: np.ndarray, groups: np.ndarray, device: str) -> dict:
    gkf = GroupKFold(n_splits=5)
    oof = {k: np.zeros_like(y) for k in ["ridge", "unikp_tree", "dlkcat_attn", "saprot_mlp", "esm_3d_contacts_mlp", "fused_3d_saprot_mlp"]}
    X_ec = np.hstack([X_esm, X_cat])
    X_fused_seq = np.hstack([X_esm, X_cat, X_saprot])

    for fold, (tr, te) in enumerate(gkf.split(X_esm, y, groups)):
        torch.manual_seed(SEED + fold)
        s_esm = StandardScaler().fit(X_esm[tr])
        s_ec = StandardScaler().fit(X_ec[tr])
        s_cm = StandardScaler().fit(X_cmap[tr])
        s_sap = StandardScaler().fit(X_saprot[tr])
        s_fs = StandardScaler().fit(X_fused_seq[tr])
        s_sub = StandardScaler().fit(X_sub[tr])

        Xe_tr, Xe_te = s_esm.transform(X_esm[tr]), s_esm.transform(X_esm[te])
        Xec_tr, Xec_te = s_ec.transform(X_ec[tr]), s_ec.transform(X_ec[te])
        Xcm_tr, Xcm_te = s_cm.transform(X_cmap[tr]), s_cm.transform(X_cmap[te])
        Xsap_tr, Xsap_te = s_sap.transform(X_saprot[tr]), s_sap.transform(X_saprot[te])
        Xfs_tr, Xfs_te = s_fs.transform(X_fused_seq[tr]), s_fs.transform(X_fused_seq[te])
        Xsub_tr, Xsub_te = s_sub.transform(X_sub[tr]), s_sub.transform(X_sub[te])

        oof["ridge"][te] = Ridge(alpha=25.0).fit(np.hstack([Xe_tr, Xsub_tr]), y[tr]).predict(np.hstack([Xe_te, Xsub_te]))

        et = ExtraTreesRegressor(n_estimators=200, max_features="sqrt", random_state=SEED + fold, n_jobs=-1)
        hgb = HistGradientBoostingRegressor(max_iter=150, max_depth=5, learning_rate=0.05, random_state=SEED + fold)
        oof["unikp_tree"][te] = 0.5 * et.fit(np.hstack([Xe_tr, Xsub_tr]), y[tr]).predict(np.hstack([Xe_te, Xsub_te])) + 0.5 * hgb.fit(np.hstack([Xe_tr, Xsub_tr]), y[tr]).predict(np.hstack([Xe_te, Xsub_te]))

        t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
        ty = t(y[tr])
        oof["dlkcat_attn"][te] = train_reg(CrossAttentionKineticsNet(Xe_tr.shape[1], Xsub_tr.shape[1]).to(device), [t(Xe_tr), t(Xsub_tr)], ty, [t(Xe_te), t(Xsub_te)])
        oof["saprot_mlp"][te] = train_reg(CrossModalNet(Xsap_tr.shape[1], Xsub_tr.shape[1]).to(device), [t(Xsap_tr), t(Xsub_tr)], ty, [t(Xsap_te), t(Xsub_te)])
        oof["esm_3d_contacts_mlp"][te] = train_reg(CrossModalNet(Xec_tr.shape[1], Xsub_tr.shape[1], Xcm_tr.shape[1]).to(device), [t(Xec_tr), t(Xsub_tr), t(Xcm_tr)], ty, [t(Xec_te), t(Xsub_te), t(Xcm_te)])
        oof["fused_3d_saprot_mlp"][te] = train_reg(CrossModalNet(Xfs_tr.shape[1], Xsub_tr.shape[1], Xcm_tr.shape[1]).to(device), [t(Xfs_tr), t(Xsub_tr), t(Xcm_tr)], ty, [t(Xfs_te), t(Xsub_te), t(Xcm_te)])

    return {"n_clusters": int(len(np.unique(groups))), **{k: bootstrap_rho(y, v) for k, v in oof.items()}}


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
            Descriptors.MolWt(mol) / 500.0, Descriptors.MolLogP(mol) / 5.0, Descriptors.TPSA(mol) / 150.0,
            Descriptors.NumHDonors(mol) / 5.0, Descriptors.NumHAcceptors(mol) / 10.0,
            Descriptors.NumRotatableBonds(mol) / 10.0, Descriptors.NumAromaticRings(mol) / 4.0,
        ], dtype=np.float32)
        rows.append({"enzyme": enz, "seq": seq, "log10_kcat_km": float(np.log10(kcat_km)), "fp": fp, "physchem": physchem})

    df = pd.DataFrame(rows)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    unique_seqs = df["seq"].unique().tolist()

    # 1. ESM-2 650M + Built-in 3D Contact-Map Head (186/186 sequences)
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    mlm = EsmForMaskedLM.from_pretrained("facebook/esm2_t33_650M_UR50D", attn_implementation="eager", torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    esm_cache, cat_cache, cmap_cache = {}, {}, {}
    with torch.no_grad():
        for s in unique_seqs:
            t = tok(s[:1022], return_tensors="pt", truncation=True, max_length=1024).to(device)
            out = mlm.esm(**t, output_attentions=True)
            hs = out.last_hidden_state.float()[0]
            mask = t["attention_mask"][0].float().unsqueeze(-1)
            g_vec = (hs * mask).sum(dim=0) / mask.sum().clamp(min=1e-9)
            esm_cache[s] = torch.nn.functional.normalize(g_vec, p=2, dim=-1).cpu().numpy()

            m = GXSXG_RE.search(s[:1020])
            cat_idx = (m.start() + 2) if m else None
            if m:
                c_pos = m.start() + 3
                c_vec = hs[max(1, c_pos - 8):min(hs.shape[0] - 1, c_pos + 9)].mean(dim=0)
            else:
                c_vec = g_vec
            cat_cache[s] = torch.nn.functional.normalize(c_vec, p=2, dim=-1).cpu().numpy()

            contacts = mlm.esm.predict_contacts(t["input_ids"], t["attention_mask"])[0].float().cpu().numpy()
            cmap_cache[s] = extract_contact_features(contacts, cat_idx)

    del mlm
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Off-the-Shelf Pretrained SaProt 650M (westlake-repl/SaProt_650M_AF2)
    sap_tok = AutoTokenizer.from_pretrained("westlake-repl/SaProt_650M_AF2")
    sap_mdl = AutoModel.from_pretrained("westlake-repl/SaProt_650M_AF2", torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    sap_cache = {}
    with torch.no_grad():
        for s in unique_seqs:
            sap_seq = "".join(aa + "#" for aa in s[:1020])
            t = sap_tok(sap_seq, return_tensors="pt", truncation=True, max_length=1024).to(device)
            hs = sap_mdl(**t).last_hidden_state.float()[0]
            mask = t["attention_mask"][0].float().unsqueeze(-1)
            vec = (hs * mask).sum(dim=0) / mask.sum().clamp(min=1e-9)
            sap_cache[s] = torch.nn.functional.normalize(vec, p=2, dim=-1).cpu().numpy()

    X_esm = np.vstack([esm_cache[s] for s in df["seq"]])
    X_cat = np.vstack([cat_cache[s] for s in df["seq"]])
    X_cmap = np.nan_to_num(np.vstack([cmap_cache[s] for s in df["seq"]]), nan=0.0, posinf=0.0, neginf=0.0)
    X_sap = np.vstack([sap_cache[s] for s in df["seq"]])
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
        "n_3d_contact_maps": int(len(cmap_cache)),
        "saprot_checkpoint": "westlake-repl/SaProt_650M_AF2",
        "enzyme_group_cv": eval_all(X_esm, X_cat, X_cmap, X_sap, X_sub, y, g_enz, device),
        "id70_cv": eval_all(X_esm, X_cat, X_cmap, X_sap, X_sub, y, g70, device),
        "id30_cv": eval_all(X_esm, X_cat, X_cmap, X_sap, X_sub, y, g30, device),
    }
    (WORK_DIR / "contacts_3d_saprot_registry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
