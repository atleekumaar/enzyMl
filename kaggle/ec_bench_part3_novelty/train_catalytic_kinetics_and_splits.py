"""Catalytic-Aware Cross-Modal MLP & Low-Homology Sequence-Identity Splits (Kaggle T4 GPU).

Evaluates on petadex/petai-labels-kinetics (434 rows, ~208 enzymes):
1. Ablation: Global ESM-2 + Morgan vs. Catalytic-Window (GxSxG +/-8aa) + Global ESM-2 + RDKit PhysChem + Morgan
2. Generalization across 5-fold Enzyme-GroupKFold and 70% / 50% / 30% Sequence-Identity Cluster Holdouts.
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
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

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
    """Greedy sequence-identity clustering at `threshold` (e.g. 0.30, 0.50, 0.70)."""
    reps: list[str] = []
    seq_to_cluster: dict[str, int] = {}
    for s in sorted(set(seqs), key=len, reverse=True):
        assigned = -1
        for cid, rep in enumerate(reps):
            len_ratio = min(len(s), len(rep)) / max(1, max(len(s), len(rep)))
            if len_ratio < threshold:
                continue
            ident = SequenceMatcher(None, s[:450], rep[:450]).ratio()
            if ident >= threshold:
                assigned = cid
                break
        if assigned == -1:
            assigned = len(reps)
            reps.append(s)
        seq_to_cluster[s] = assigned
    return seq_to_cluster


class CatalyticCrossModalMLP(nn.Module):
    def __init__(self, seq_dim: int, sub_dim: int) -> None:
        super().__init__()
        self.seq_proj = nn.Sequential(nn.Linear(seq_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.30))
        self.sub_proj = nn.Sequential(nn.Linear(sub_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.20))
        self.head = nn.Sequential(nn.Linear(192, 64), nn.GELU(), nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, xs: torch.Tensor, xsub: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.seq_proj(xs), self.sub_proj(xsub)], dim=-1)).squeeze(-1)


def run_cv_mlp(X_seq: np.ndarray, X_sub: np.ndarray, y: np.ndarray, groups: np.ndarray, device: str) -> dict:
    gkf = GroupKFold(n_splits=5)
    oof_mlp = np.zeros_like(y)
    oof_ridge = np.zeros_like(y)
    for fold, (tr, te) in enumerate(gkf.split(X_seq, y, groups)):
        torch.manual_seed(SEED + fold)
        sc_s = StandardScaler().fit(X_seq[tr])
        sc_sub = StandardScaler().fit(X_sub[tr])
        X_tr_s, X_te_s = sc_s.transform(X_seq[tr]), sc_s.transform(X_seq[te])
        X_tr_sub, X_te_sub = sc_sub.transform(X_sub[tr]), sc_sub.transform(X_sub[te])

        oof_ridge[te] = Ridge(alpha=25.0).fit(np.hstack([X_tr_s, X_tr_sub]), y[tr]).predict(np.hstack([X_te_s, X_te_sub]))

        net = CatalyticCrossModalMLP(X_seq.shape[1], X_sub.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=2e-2)
        xs_t = torch.tensor(X_tr_s, dtype=torch.float32, device=device)
        xsub_t = torch.tensor(X_tr_sub, dtype=torch.float32, device=device)
        y_t = torch.tensor(y[tr], dtype=torch.float32, device=device)
        net.train()
        for _ in range(130):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(xs_t, xsub_t), y_t)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            oof_mlp[te] = net(
                torch.tensor(X_te_s, dtype=torch.float32, device=device),
                torch.tensor(X_te_sub, dtype=torch.float32, device=device),
            ).cpu().numpy()
    return {
        "n_clusters": int(len(np.unique(groups))),
        "ridge": bootstrap_rho(y, oof_ridge),
        "mlp": bootstrap_rho(y, oof_mlp),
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
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    mdl = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    global_cache, cat_cache = {}, {}
    with torch.no_grad():
        for s in df["seq"].unique():
            t = tok(s[:1022], return_tensors="pt", truncation=True, max_length=1024).to(device)
            out = mdl(**t).last_hidden_state.float()[0]  # (L_tok, 1280)
            mask = t["attention_mask"][0].float().unsqueeze(-1)
            g_vec = (out * mask).sum(dim=0) / mask.sum().clamp(min=1e-9)
            global_cache[s] = torch.nn.functional.normalize(g_vec, p=2, dim=-1).cpu().numpy()

            # Catalytic-window pooling around GxSxG motif (+/-8 aa) or fallback to global mean
            m = GXSXG_RE.search(s[:1020])
            if m:
                c_pos = m.start() + 3  # 1-indexed token for Ser in GxSxG
                lo = max(1, c_pos - 8)
                hi = min(out.shape[0] - 1, c_pos + 9)
                c_vec = out[lo:hi].mean(dim=0)
            else:
                c_vec = g_vec
            cat_cache[s] = torch.nn.functional.normalize(c_vec, p=2, dim=-1).cpu().numpy()

    X_global = np.vstack([global_cache[s] for s in df["seq"]])
    X_cat = np.vstack([cat_cache[s] for s in df["seq"]])
    X_seq_cat = np.hstack([X_global, X_cat])
    X_fp = np.vstack(df["fp"].tolist())
    X_sub_rich = np.hstack([X_fp, np.vstack(df["physchem"].tolist())])
    y = df["log10_kcat_km"].to_numpy(dtype=np.float32)

    g_enz = df["enzyme"].to_numpy()
    c70 = cluster_sequences(df["seq"].tolist(), 0.70)
    c50 = cluster_sequences(df["seq"].tolist(), 0.50)
    c30 = cluster_sequences(df["seq"].tolist(), 0.30)
    g70 = np.array([c70[s] for s in df["seq"]])
    g50 = np.array([c50[s] for s in df["seq"]])
    g30 = np.array([c30[s] for s in df["seq"]])

    out = {
        "seed": SEED,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_rows": int(len(df)),
        "n_enzymes": int(df["enzyme"].nunique()),
        "n_gxsxg_hits": int(sum(1 for s in df["seq"].unique() if GXSXG_RE.search(s[:1020]))),
        "n_unique_seqs": int(df["seq"].nunique()),
        "enzyme_group_global_fp": run_cv_mlp(X_global, X_fp, y, g_enz, device),
        "enzyme_group_catalytic_rich": run_cv_mlp(X_seq_cat, X_sub_rich, y, g_enz, device),
        "id70_catalytic_rich": run_cv_mlp(X_seq_cat, X_sub_rich, y, g70, device),
        "id50_catalytic_rich": run_cv_mlp(X_seq_cat, X_sub_rich, y, g50, device),
        "id30_catalytic_rich": run_cv_mlp(X_seq_cat, X_sub_rich, y, g30, device),
    }
    (WORK_DIR / "part3_catalytic_splits_registry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
