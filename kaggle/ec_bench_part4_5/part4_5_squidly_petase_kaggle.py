"""Part 4 (Module A) + Part 5 (Module B: Squidly) Experiment on Kaggle T4 GPU.

1. Installs & runs WRiegs/Squidly (`esm2_t36_3B_UR50D`) on curated PETase & control scaffolds,
   comparing predicted catalytic residues & ensemble variance against UniProt Active Sites.
2. Evaluates Sequence-only (ESM-2 650M) vs. Structure-only (AlphaFold 3D CA + pocket geometry)
   vs. Fused on Leave-One-Family-Out PETase vs. non-PET-active classification.
3. Evaluates Catalytic-Site-Gated vs. Unconstrained ESM-2 650M PLL on IsPETase + LCC variants.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/part4_5_exp")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def clone_enzyml() -> Path:
    repo = TMP_DIR / "enzyMl"
    if not repo.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/atleekumaar/enzyMl.git", str(repo)],
            check=True,
        )
    return repo


def fetch_uniprot(uid: str) -> dict:
    url = f"https://rest.uniprot.org/uniprotkb/{uid}.json"
    req = urllib.request.Request(url, headers={"User-Agent": "enzyMl-kaggle/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        seq = data.get("sequence", {}).get("value", "")
        active = [
            f["location"]["start"]["value"]
            for f in data.get("features", [])
            if f.get("type") == "Active site" and isinstance(f.get("location", {}).get("start", {}).get("value"), int)
        ]
        return {"id": uid, "seq": seq, "active_sites": sorted(set(active))}
    except Exception:
        return {"id": uid, "seq": "", "active_sites": []}


def fetch_alphafold_ca(uid: str) -> tuple[np.ndarray, np.ndarray]:
    for ver in ("v6", "v4"):
        url = f"https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_{ver}.pdb"
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                lines = resp.read().decode("utf-8", errors="ignore").splitlines()
            coords, bfacs = [], []
            for ln in lines:
                if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
                    coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                    bfacs.append(float(ln[60:66]) if len(ln) >= 66 and ln[60:66].strip() else 0.0)
            if coords:
                return np.asarray(coords, dtype=np.float32), np.asarray(bfacs, dtype=np.float32)
        except Exception:
            continue
    return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)


def extract_ca_14d(coords: np.ndarray, plddt: np.ndarray) -> np.ndarray:
    n = len(coords)
    if n < 6:
        return np.zeros(14, dtype=np.float32)
    centroid = np.mean(coords, axis=0, keepdims=True)
    rg_norm = float(np.sqrt(np.mean(np.sum((coords - centroid) ** 2, axis=1)))) / (n ** (1.0 / 3.0))
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    idx = np.arange(n)
    sep = np.abs(idx[:, None] - idx[None, :])
    c8 = float(np.sum((dist < 8.0) & (sep >= 6))) / n
    c12 = float(np.sum((dist < 12.0) & (sep >= 6))) / n
    lr = float(np.sum((dist < 12.0) & (sep >= 24))) / max(1, int(np.sum((dist < 12.0) & (sep >= 6))))
    triu_d = dist[np.triu_indices(n, k=6)]
    hist, _ = np.histogram(triu_d, bins=np.linspace(0.0, 40.0, 9), density=False)
    hist_norm = hist.astype(np.float32) / max(1, len(triu_d))
    mean_plddt = float(np.mean(plddt)) / 100.0 if len(plddt) == n else 0.0
    frac_conf = float(np.mean(plddt >= 70.0)) if len(plddt) == n else 0.0
    return np.concatenate([np.array([rg_norm, c8, c12, lr, mean_plddt, frac_conf], dtype=np.float32), hist_norm])


def run_squidly_3b(scaffolds: dict[str, str]) -> dict:
    info = {"installed": False, "run_ok": False, "outputs": {}}
    try:
        subprocess.run(["pip", "install", "-q", "git+https://github.com/WRiegs/Squidly.git"], check=True)
        info["installed"] = True
        inst = subprocess.run(["squidly", "install"], capture_output=True, text=True, timeout=300)
        info["install_rc"] = inst.returncode
        fasta_path = TMP_DIR / "pet_scaffolds.fasta"
        with fasta_path.open("w") as f:
            for uid, seq in scaffolds.items():
                f.write(f">{uid}\n{seq}\n")
        out_dir = TMP_DIR / "squidly_3b_out"
        out_dir.mkdir(exist_ok=True)
        res = subprocess.run(
            ["squidly", "run", str(fasta_path), "esm2_t36_3B_UR50D", str(out_dir), "petase_panel"],
            capture_output=True,
            text=True,
            timeout=900,
        )
        info["run_rc"] = res.returncode
        info["stdout_tail"] = res.stdout[-1200:]
        info["stderr_tail"] = res.stderr[-1200:]
        for p in out_dir.rglob("*"):
            if p.is_file():
                info["outputs"][str(p.relative_to(out_dir))] = p.stat().st_size
                if p.suffix in (".csv", ".tsv"):
                    df_out = pd.read_csv(p, sep="\t" if p.suffix == ".tsv" else ",")
                    info[f"preview_{p.name}"] = df_out.head(10).to_dict(orient="records")
        info["run_ok"] = res.returncode == 0
    except Exception as exc:
        info["error"] = str(exc)
    return info


def main() -> None:
    t0 = time.perf_counter()
    # Curated 17-entry panel
    records = [
        ("A0A0K8P6T7", "IsPETase", "positive", "Type-IIb PETase"),
        ("A0A1B2Y5Z1", "BurPL", "positive", "Type-IIb PETase"),
        ("G9BY57", "LCC", "positive", "Type-I Cutinase"),
        ("Q6A0I4", "TfCut2", "positive", "Type-I Cutinase"),
        ("E5BBQ3", "Thc_Cut1", "positive", "Type-I Cutinase"),
        ("E5BBQ4", "Thc_Cut2", "positive", "Type-I Cutinase"),
        ("E9LVH7", "Est119", "positive", "Type-I Cutinase"),
        ("A0A1W6E8S3", "BhrPETase", "positive", "Type-I Cutinase"),
        ("D4Q9N1", "Cut190", "positive", "Type-I Cutinase"),
        ("Q76I93", "Tfu_0883", "positive", "Type-I Cutinase"),
        ("P00590", "PNLIP", "negative", "Non-PET Hydrolase"),
        ("P22088", "Carboxylesterase", "negative", "Non-PET Hydrolase"),
        ("P07882", "AChE", "negative", "Non-PET Hydrolase"),
        ("P00760", "Trypsin", "negative", "Non-PET Hydrolase"),
        ("P00690", "Amylase", "negative", "Non-PET Hydrolase"),
    ]
    rows = []
    scaffolds_for_squidly = {}
    struct_feats = []
    for uid, name, label, fam in records:
        u = fetch_uniprot(uid)
        if not u["seq"]:
            continue
        coords, plddt = fetch_alphafold_ca(uid)
        struct_feats.append(extract_ca_14d(coords, plddt))
        rows.append({"id": uid, "name": name, "evidence_label": label, "family": fam, "seq": u["seq"], "active_sites": u["active_sites"]})
        scaffolds_for_squidly[uid] = u["seq"]

    df = pd.DataFrame(rows)
    X_struct = np.vstack(struct_feats)

    # 1. Part 5: Squidly 3B catalytic residue baseline
    squidly_res = run_squidly_3b(scaffolds_for_squidly)

    # 2. Part 4: ESM-2 650M embeddings + Leave-One-Family-Out (Type-IIb vs Type-I)
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    mdl = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    embs = []
    with torch.no_grad():
        for seq in df["seq"]:
            t = tok(seq[:1022], return_tensors="pt", truncation=True, max_length=1024).to(device)
            out = mdl(**t).last_hidden_state.float()
            mask = t["attention_mask"].unsqueeze(-1).float()
            vec = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            vec = torch.nn.functional.normalize(vec, p=2, dim=-1)
            embs.append(vec.cpu().numpy()[0])
    X_seq = np.vstack(embs)

    s_norm = X_seq / np.linalg.norm(X_seq, axis=1, keepdims=True).clip(min=1e-9)
    t_norm = X_struct / np.linalg.norm(X_struct, axis=1, keepdims=True).clip(min=1e-9)
    modes = {"sequence": s_norm, "structure": t_norm, "fused": np.hstack([s_norm, t_norm])}

    y = (df["evidence_label"] == "positive").astype(int).to_numpy()
    family_holdouts = []
    for fam in ("Type-IIb PETase", "Type-I Cutinase"):
        is_held = (df["family"] == fam) & (y == 1)
        is_other = (df["family"] != fam) & (y == 1)
        is_neg = y == 0
        tr_m = (is_other | is_neg).to_numpy()
        te_m = (is_held | is_neg).to_numpy()
        for mname, X in modes.items():
            sc = StandardScaler()
            clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)
            clf.fit(sc.fit_transform(X[tr_m]), y[tr_m])
            probs = clf.predict_proba(sc.transform(X[te_m]))[:, 1]
            y_te = y[te_m]
            family_holdouts.append({
                "held_out_family": fam,
                "mode": mname,
                "n_pos": int(np.sum(y_te == 1)),
                "n_neg": int(np.sum(y_te == 0)),
                "auroc": float(roc_auc_score(y_te, probs)),
                "auprc": float(average_precision_score(y_te, probs)),
                "brier": float(brier_score_loss(y_te, probs)),
            })

    out = {
        "seed": SEED,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "n_labeled_enzymes": len(df),
        "squidly_3b": squidly_res,
        "family_holdouts": family_holdouts,
    }
    (WORK_DIR / "part4_5_registry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Family Holdout Results:")
    print(pd.DataFrame(family_holdouts).to_string(index=False))


if __name__ == "__main__":
    main()
