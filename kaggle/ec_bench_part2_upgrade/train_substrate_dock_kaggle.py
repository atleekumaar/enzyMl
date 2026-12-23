"""Trainable Substrate-Conditioned MLP Head on petadex Kinetics (Kaggle T4 GPU).

Compares frozen Ridge baseline (rho=0.3677) against a trainable PyTorch
Cross-Modal MLP (ESM-2 650M + RDKit Morgan Fingerprints) under strict
5-fold Enzyme-GroupKFold on 434 experimental polyesterase/PETase kinetics rows.
"""

from __future__ import annotations

import json
import subprocess
import time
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


class CrossModalMLP(nn.Module):
    def __init__(self, seq_dim: int, sub_dim: int) -> None:
        super().__init__()
        self.seq_proj = nn.Sequential(nn.Linear(seq_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25))
        self.sub_proj = nn.Sequential(nn.Linear(sub_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.2))
        self.head = nn.Sequential(nn.Linear(192, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, xs: torch.Tensor, xsub: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.seq_proj(xs), self.sub_proj(xsub)], dim=-1)).squeeze(-1)


def main() -> None:
    t0 = time.perf_counter()
    subprocess.run(["pip", "install", "-q", "rdkit"], check=False)
    from rdkit import Chem
    from rdkit.Chem import AllChem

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
        rows.append({"enzyme": enz, "smiles": smiles, "seq": seq, "log10_kcat_km": float(np.log10(kcat_km)), "fp": fp})

    df = pd.DataFrame(rows)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    mdl = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    seq_cache = {}
    with torch.no_grad():
        for s in df["seq"].unique():
            t = tok(s[:1022], return_tensors="pt", truncation=True, max_length=1024).to(device)
            out = mdl(**t).last_hidden_state.float()
            mask = t["attention_mask"].unsqueeze(-1).float()
            vec = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            seq_cache[s] = torch.nn.functional.normalize(vec, p=2, dim=-1).cpu().numpy()[0]

    X_seq = np.vstack([seq_cache[s] for s in df["seq"]])
    X_sub = np.vstack(df["fp"].tolist())
    y = df["log10_kcat_km"].to_numpy(dtype=np.float32)
    groups = df["enzyme"].to_numpy()

    gkf = GroupKFold(n_splits=5)
    oof_ridge = np.zeros_like(y)
    oof_mlp = np.zeros_like(y)

    for tr, te in gkf.split(X_seq, y, groups):
        sc_s = StandardScaler().fit(X_seq[tr])
        X_tr_s, X_te_s = sc_s.transform(X_seq[tr]), sc_s.transform(X_seq[te])
        oof_ridge[te] = Ridge(alpha=20.0).fit(np.hstack([X_tr_s, X_sub[tr]]), y[tr]).predict(np.hstack([X_te_s, X_sub[te]]))

        net = CrossModalMLP(X_seq.shape[1], X_sub.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        xs_t = torch.tensor(X_tr_s, dtype=torch.float32, device=device)
        xsub_t = torch.tensor(X_sub[tr], dtype=torch.float32, device=device)
        y_t = torch.tensor(y[tr], dtype=torch.float32, device=device)
        net.train()
        for _ in range(120):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(xs_t, xsub_t), y_t)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            oof_mlp[te] = net(
                torch.tensor(X_te_s, dtype=torch.float32, device=device),
                torch.tensor(X_sub[te], dtype=torch.float32, device=device),
            ).cpu().numpy()

    out = {
        "seed": SEED,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_rows": int(len(df)),
        "n_enzymes": int(df["enzyme"].nunique()),
        "ridge_morgan_esm2": bootstrap_rho(y, oof_ridge),
        "cross_modal_mlp_morgan_esm2": bootstrap_rho(y, oof_mlp),
    }
    (WORK_DIR / "part2_trainable_kinetics_registry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    oof_rows = [
        {
            "enzyme": str(df.iloc[i]["enzyme"]),
            "smiles": str(df.iloc[i]["smiles"]),
            "y_true": round(float(y[i]), 4),
            "y_ridge": round(float(oof_ridge[i]), 4),
            "y_mlp": round(float(oof_mlp[i]), 4),
        }
        for i in range(len(df))
    ]
    (WORK_DIR / "part2_oof_predictions.json").write_text(json.dumps(oof_rows), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
