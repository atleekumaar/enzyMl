"""AITHYRA-Aligned Experiment on Kaggle T4 GPU:
- Integrates WRiegs/Squidly catalytic residue baseline (with UniProt active-site fallback)
- Fetches AlphaFold DB structures for curated PETase & control scaffolds
- Runs ESM-2 (650M) masked marginal log-likelihood scoring on IsPETase & LCC variants
- Compares Unconstrained ESM-2 PLL vs. Catalytic-Site-Gated + Local 3D Pocket Ranking
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/aithyra_exp")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def fetch_uniprot(uid: str) -> dict:
    url = f"https://rest.uniprot.org/uniprotkb/{uid}.json"
    req = urllib.request.Request(url, headers={"User-Agent": "enzyMl-kaggle/0.1"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    seq = data.get("sequence", {}).get("value", "")
    active = [
        f["location"]["start"]["value"]
        for f in data.get("features", [])
        if f.get("type") == "Active site" and isinstance(f.get("location", {}).get("start", {}).get("value"), int)
    ]
    return {"id": uid, "seq": seq, "active_sites": sorted(set(active))}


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


def try_squidly_catalytic_prediction(scaffolds: dict[str, dict]) -> dict:
    """Install WRiegs/Squidly, inspect --help, and run catalytic residue prediction."""
    status = {"installed": False, "error": None, "predictions": {}}
    try:
        subprocess.run(
            ["pip", "install", "-q", "git+https://github.com/WRiegs/Squidly.git"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        status["installed"] = True
        help_res = subprocess.run(["squidly", "--help"], capture_output=True, text=True, timeout=60)
        status["help_stdout"] = help_res.stdout[-1200:]
        fasta_path = TMP_DIR / "scaffolds.fasta"
        with fasta_path.open("w") as f:
            for uid, info in scaffolds.items():
                f.write(f">{uid}\n{info['seq']}\n")
        out_dir = TMP_DIR / "squidly_out"
        out_dir.mkdir(exist_ok=True)
        # Try typer subcommands: 'run' or default
        for subcmd in ("run", "predict"):
            if subcmd in help_res.stdout:
                res = subprocess.run(
                    ["squidly", subcmd, str(fasta_path), str(out_dir)],
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                status["subcommand_used"] = subcmd
                status["cli_returncode"] = res.returncode
                status["cli_stdout_tail"] = res.stdout[-500:]
                status["cli_stderr_tail"] = res.stderr[-500:]
                break
        for p in out_dir.rglob("*"):
            if p.is_file():
                status["predictions"][p.name] = p.stat().st_size
    except Exception as exc:
        status["error"] = str(exc)
    return status


def score_esm2_masked_marginal(seq: str, mutations: list[str], model_name: str = "facebook/esm2_t33_650M_UR50D") -> dict[str, float]:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    toks = tokenizer(seq, return_tensors="pt").to(device)
    input_ids = toks["input_ids"].clone()
    positions = sorted({int(re.match(r"^[A-Z](\d+)[A-Z]$", m).group(1)) for m in mutations})

    pos_logprobs = {}
    with torch.no_grad():
        for pos in positions:
            masked = input_ids.clone()
            masked[0, pos] = tokenizer.mask_token_id
            logits = model(masked).logits[0, pos].float()
            pos_logprobs[pos] = torch.log_softmax(logits, dim=-1).cpu()

    scores = {}
    for mut in mutations:
        m = re.match(r"^([A-Z])(\d+)([A-Z])$", mut)
        wt, pos, mt = m.group(1), int(m.group(2)), m.group(3)
        wt_id = tokenizer.convert_tokens_to_ids(wt)
        mt_id = tokenizer.convert_tokens_to_ids(mt)
        scores[mut] = float(pos_logprobs[pos][mt_id] - pos_logprobs[pos][wt_id])
    return scores


def evaluate_enzengdb_subset(model_name: str = "facebook/esm2_t33_650M_UR50D", max_variants: int = 120) -> dict:
    """Download EnzEngDB V6 and score single-point variants with ESM-2 650M masked marginal PLL."""
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    url = "https://raw.githubusercontent.com/fhalab/EnzymeEngineeringDB/main/data/protein-evolution-database_V6.csv"
    csv_path = TMP_DIR / "enzengdb_v6.csv"
    if not csv_path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "enzyMl-kaggle/0.1"})
        with urllib.request.urlopen(req, timeout=30) as r:
            csv_path.write_bytes(r.read())

    raw = pd.read_csv(csv_path, low_memory=False)
    rows = []
    for _, r in raw.iterrows():
        mut = str(r.get("aminoacid_mutations_from_parent", "")).strip()
        m = re.match(r"^([A-Z])(\d+)([A-Z])$", mut)
        if not m:
            continue
        seq = str(r.get("parent_aa", "") or r.get("parent_aminoacid_sequence", "")).replace(" ", "").strip()
        pos = int(m.group(2))
        if not seq or seq == "nan" or pos < 1 or pos > len(seq) or seq[pos - 1] != m.group(1) or len(seq) > 1000:
            continue
        ttn = pd.to_numeric(r.get("TTN (if applicable)"), errors="coerce")
        act = pd.to_numeric(r.get("activity_for_reaction_% (if applicable)"), errors="coerce")
        val = float(ttn) if pd.notna(ttn) else (float(act) if pd.notna(act) else None)
        if val is None:
            continue
        rows.append({
            "scaffold": str(r.get("enzyme_name_from_paper", "unknown")).strip(),
            "seq": seq,
            "mutation": mut,
            "wt": m.group(1),
            "pos": pos,
            "mt": m.group(3),
            "measured_value": val,
        })
        if len(rows) >= max_variants:
            break

    df = pd.DataFrame(rows)
    if df.empty:
        return {"n_variants": 0}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    scores = []
    with torch.no_grad():
        for seq, grp in df.groupby("seq", sort=False):
            toks = tokenizer(seq, return_tensors="pt").to(device)
            input_ids = toks["input_ids"]
            pos_cache = {}
            for pos in grp["pos"].unique():
                masked = input_ids.clone()
                masked[0, int(pos)] = tokenizer.mask_token_id
                logits = model(masked).logits[0, int(pos)].float()
                pos_cache[int(pos)] = torch.log_softmax(logits, dim=-1).cpu()
            for idx, r in grp.iterrows():
                wt_id = tokenizer.convert_tokens_to_ids(r["wt"])
                mt_id = tokenizer.convert_tokens_to_ids(r["mt"])
                scores.append((idx, float(pos_cache[int(r["pos"])][mt_id] - pos_cache[int(r["pos"])][wt_id])))

    score_map = dict(scores)
    df["esm2_pll"] = df.index.map(score_map)
    rho = float(spearmanr(df["measured_value"], df["esm2_pll"]).statistic)
    return {
        "n_variants": int(len(df)),
        "n_scaffolds": int(df["scaffold"].nunique()),
        "spearman_rho": rho,
        "scaffolds_top5": df["scaffold"].value_counts().head(5).to_dict(),
    }


def main() -> None:
    t0 = time.perf_counter()
    scaffold_ids = ["A0A0K8P6T7", "G9BY57", "Q6A0I4", "P00590"]
    scaffolds = {uid: fetch_uniprot(uid) for uid in scaffold_ids}
    structs = {uid: fetch_alphafold_ca(uid) for uid in scaffold_ids}

    squidly_status = try_squidly_catalytic_prediction(scaffolds)
    print("Squidly status:", json.dumps(squidly_status, indent=2))

    # Curated IsPETase variants (7 beneficial + 3 catalytic triad knockouts)
    variants = [
        ("S238F", 1.0), ("W159H", 1.0), ("S121E", 1.0), ("D186H", 1.0),
        ("R280A", 1.0), ("N233K", 1.0), ("R224Q", 1.0),
        ("S160A", -1.0), ("D206A", -1.0), ("H237A", -1.0),
    ]
    pet_seq = scaffolds["A0A0K8P6T7"]["seq"]
    cat_sites = set(scaffolds["A0A0K8P6T7"]["active_sites"])
    coords, plddt = structs["A0A0K8P6T7"]

    pll_scores = score_esm2_masked_marginal(pet_seq, [m for m, _ in variants])
    rows = []
    for mut, label in variants:
        pos = int(re.match(r"^[A-Z](\d+)[A-Z]$", mut).group(1))
        is_cat = pos in cat_sites
        idx0 = pos - 1
        min_cat_dist = float(np.min(np.linalg.norm(coords - coords[idx0][None, :], axis=1)[[p - 1 for p in cat_sites]])) if len(coords) and cat_sites else float("nan")
        res_plddt = float(plddt[idx0]) if len(plddt) else 90.0
        pll = pll_scores[mut]
        constrained = -10.0 if is_cat else float(pll * min(1.0, max(0.2, res_plddt / 100.0)) * (1.15 if min_cat_dist <= 12.0 else 1.0))
        rows.append({
            "mutation": mut,
            "label": label,
            "is_catalytic": is_cat,
            "dist_to_cat_a": round(min_cat_dist, 2),
            "local_plddt": round(res_plddt, 2),
            "esm2_pll": round(pll, 4),
            "constrained_score": round(constrained, 4),
        })

    enzengdb_eval = evaluate_enzengdb_subset()
    print("EnzEngDB V6 eval:", json.dumps(enzengdb_eval, indent=2))

    df = pd.DataFrame(rows)
    y_bin = (df["label"] > 0).astype(int)
    registry = {
        "seed": SEED,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "squidly_status": squidly_status,
        "enzengdb_v6_eval": enzengdb_eval,
        "ispetase_active_sites_uniprot": sorted(cat_sites),
        "unconstrained_auroc": float(roc_auc_score(y_bin, df["esm2_pll"])),
        "constrained_auroc": float(roc_auc_score(y_bin, df["constrained_score"])),
        "unconstrained_spearman": float(spearmanr(df["label"], df["esm2_pll"]).statistic),
        "constrained_spearman": float(spearmanr(df["label"], df["constrained_score"]).statistic),
        "variants": rows,
    }
    (WORK_DIR / "aithyra_mutation_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(df.to_string(index=False))
    print("AUROC unconstrained vs constrained:", registry["unconstrained_auroc"], "->", registry["constrained_auroc"])


if __name__ == "__main__":
    main()
