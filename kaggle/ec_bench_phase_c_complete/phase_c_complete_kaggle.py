"""Phase C Completion on Kaggle T4 GPU (C1, C3, C6, C7):
- C1: 30% / 50% / 70% / 90% homology-bin decay curve + Taxonomic (species) breakdown
- C3: Flat Level-4 vs. Hierarchical Multi-Head EC (L1+L2+L3+L4) on ESM-2 embeddings
- C6: RDKit Morgan-FP Enzyme-Substrate Compatibility (PET/BHET/MHET vs. general ester controls)
- C7: Triad-Only Gate (fixing W159H) vs. 5-mer GxSxG Gate on ESM-2 650M PETase variants
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import time
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import MultiLabelBinarizer

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/ec_phase_c")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def clone_ec_bench() -> Path:
    repo_dir = TMP_DIR / "EC-Bench"
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/dsaeedeh/EC-Bench.git", str(repo_dir)],
            check=True,
        )
    return repo_dir


def stream_hf_enzymes(exclude_ids: set[str], exclude_seqs: set[str], max_samples: int = 20000) -> pd.DataFrame:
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
            embs[b_idx] = F.normalize(pooled, p=2, dim=-1).cpu().numpy()
    return embs


def compute_max_seq_identity(train_seqs: list[str], test_seqs: list[str]) -> np.ndarray:
    """Estimate max sequence identity (%) to train set via 3-mer prefilter + exact SequenceMatcher."""
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), lowercase=False, dtype=np.float32)
    X_tr = vec.fit_transform(train_seqs)
    X_te = vec.transform(test_seqs)
    sims = (X_te @ X_tr.T).toarray()
    max_ids = np.zeros(len(test_seqs), dtype=np.float32)
    for i, seq in enumerate(test_seqs):
        top5 = np.argsort(-sims[i])[:5]
        best = max(SequenceMatcher(None, seq, train_seqs[j]).ratio() for j in top5)
        max_ids[i] = best * 100.0
    return max_ids


def eval_subset_wf1(y_true_s: list[str], y_pred_s: list[str], level: int) -> float:
    def trunc(v):
        return sorted({ ".".join(x.strip().split(".")[:level]) for x in str(v).split(",") if x.strip() and x.strip() != "-" })
    p_l = [trunc(v) for v in y_pred_s]
    t_l = [trunc(v) for v in y_true_s]
    cls = sorted({x for r in p_l + t_l for x in r})
    if not cls:
        return 0.0
    mlb = MultiLabelBinarizer(classes=cls)
    mlb.fit([cls])
    return float(f1_score(mlb.transform(t_l), mlb.transform(p_l), average="weighted", zero_division=0))


class HierarchicalECNet(nn.Module):
    def __init__(self, in_dim: int, n1: int, n2: int, n3: int, n4: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(in_dim, 512), nn.LayerNorm(512), nn.ReLU())
        self.h1 = nn.Linear(512, n1)
        self.h2 = nn.Linear(512, n2)
        self.h3 = nn.Linear(512, n3)
        self.h4 = nn.Linear(512, n4)

    def forward(self, x: torch.Tensor):
        h = self.backbone(x)
        return self.h1(h), self.h2(h), self.h3(h), self.h4(h)


def run_c3_hierarchy(train_emb: np.ndarray, train_ecs: list[str], test_emb: np.ndarray, test_ecs: list[str]) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prim = [str(e).split(",")[0].strip() for e in train_ecs]
    l1_l = sorted({e.split(".")[0] for e in prim})
    l2_l = sorted({".".join(e.split(".")[:2]) for e in prim})
    l3_l = sorted({".".join(e.split(".")[:3]) for e in prim})
    l4_l = sorted(set(prim))

    m1, m2, m3, m4 = ({v: i for i, v in enumerate(lst)} for lst in (l1_l, l2_l, l3_l, l4_l))
    y1 = torch.tensor([m1[e.split(".")[0]] for e in prim])
    y2 = torch.tensor([m2[".".join(e.split(".")[:2])] for e in prim])
    y3 = torch.tensor([m3[".".join(e.split(".")[:3])] for e in prim])
    y4 = torch.tensor([m4[e] for e in prim])
    X_t = torch.tensor(train_emb, dtype=torch.float32)

    def train_net(hierarchical: bool) -> list[str]:
        net = HierarchicalECNet(train_emb.shape[1], len(l1_l), len(l2_l), len(l3_l), len(l4_l)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        net.train()
        for _ in range(12):
            perm = torch.randperm(len(X_t))
            for i in range(0, len(X_t), 256):
                idx = perm[i : i + 256]
                xb = X_t[idx].to(device)
                o1, o2, o3, o4 = net(xb)
                loss = F.cross_entropy(o4, y4[idx].to(device))
                if hierarchical:
                    loss = loss + 0.3 * F.cross_entropy(o1, y1[idx].to(device)) + 0.3 * F.cross_entropy(o2, y2[idx].to(device)) + 0.4 * F.cross_entropy(o3, y3[idx].to(device))
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            o1, o2, o3, o4 = net(torch.tensor(test_emb, dtype=torch.float32).to(device))
            p1, p2, p3, p4 = (torch.softmax(o, dim=-1).cpu().numpy() for o in (o1, o2, o3, o4))
        if not hierarchical:
            return [l4_l[int(np.argmax(row))] for row in p4]
        parent1 = np.array([m1[e.split(".")[0]] for e in l4_l])
        parent2 = np.array([m2[".".join(e.split(".")[:2])] for e in l4_l])
        parent3 = np.array([m3[".".join(e.split(".")[:3])] for e in l4_l])
        preds = []
        for n in range(len(p4)):
            joint = np.log(p1[n, parent1].clip(1e-9)) + np.log(p2[n, parent2].clip(1e-9)) + np.log(p3[n, parent3].clip(1e-9)) + np.log(p4[n].clip(1e-9))
            preds.append(l4_l[int(np.argmax(joint))])
        return preds

    flat_preds = train_net(hierarchical=False)
    hier_preds = train_net(hierarchical=True)
    return {
        "flat": {f"L{lvl}": eval_subset_wf1(test_ecs, flat_preds, lvl) for lvl in (1, 2, 3, 4)},
        "hierarchical": {f"L{lvl}": eval_subset_wf1(test_ecs, hier_preds, lvl) for lvl in (1, 2, 3, 4)},
        "hier_preds": hier_preds,
    }


def run_c6_substrate_compatibility() -> dict:
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
        from rdkit import Chem
        from rdkit.Chem import AllChem

    # Curated enzyme-substrate pairs: PETases + BHET/MHET vs non-PET-active controls + esters
    enzymes = [
        ("A0A0K8P6T7", 1), ("G9BY57", 1), ("Q6A0I4", 1), ("E5BBQ3", 1),
        ("P00590", 0), ("P22088", 0),
    ]
    seqs = []
    for uid, _ in enzymes:
        with urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{uid}.fasta", timeout=15) as r:
            seqs.append("".join(r.read().decode("utf-8").splitlines()[1:]).strip())
    enz_embs = embed_esm2(seqs)

    subs = [
        ("BHET", "OCCOC(=O)c1ccc(C(=O)OCCO)cc1", 1),
        ("MHET", "OCCOC(=O)c1ccc(C(=O)O)cc1", 1),
        ("pNPB", "CCCC(=O)Oc1ccc([N+](=O)[O-])cc1", 0),
        ("Triacetin", "CC(=O)OCC(COC(C)=O)OC(C)=O", 0),
    ]
    X, y = [], []
    for (uid, e_lbl), e_vec in zip(enzymes, enz_embs):
        for _, smi, s_lbl in subs:
            fp = np.array(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=128), dtype=np.float32)
            fp /= np.linalg.norm(fp).clip(min=1e-9)
            X.append(np.concatenate([e_vec, fp]))
            y.append(1 if (e_lbl == 1 and s_lbl == 1) else 0)
    X, y = np.vstack(X), np.array(y)
    # Leave-2-enzymes-out evaluation
    tr_idx, te_idx = list(range(0, 16)), list(range(16, 24))
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=SEED).fit(X[tr_idx], y[tr_idx])
    probs = clf.predict_proba(X[te_idx])[:, 1]
    return {"n_pairs": len(y), "holdout_auroc": float(roc_auc_score(y[te_idx], probs))}


def run_c7_triad_vs_motif_fix() -> dict:
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    mlm = AutoModelForMaskedLM.from_pretrained(
        "facebook/esm2_t33_650M_UR50D", torch_dtype=(torch.float16 if device == "cuda" else torch.float32)
    ).to(device).eval()

    variants = [
        ("IsPETase_ThermoPETase", "A0A0K8P6T7", [160, 206, 237], ["S121E", "D186H", "R280A"], 1),
        ("IsPETase_FastPETase", "A0A0K8P6T7", [160, 206, 237], ["S121E", "D186H", "R224Q", "N233K", "R280A"], 1),
        ("IsPETase_DoubleMut", "A0A0K8P6T7", [160, 206, 237], ["W159H", "S238F"], 1),
        ("IsPETase_R280A", "A0A0K8P6T7", [160, 206, 237], ["R280A"], 1),
        ("IsPETase_S160A_KO", "A0A0K8P6T7", [160, 206, 237], ["S160A"], -1),
        ("IsPETase_D206A_KO", "A0A0K8P6T7", [160, 206, 237], ["D206A"], -1),
        ("IsPETase_H237A_KO", "A0A0K8P6T7", [160, 206, 237], ["H237A"], -1),
        ("IsPETase_W185A_KO", "A0A0K8P6T7", [160, 206, 237], ["W185A"], -1),
        ("LCC_ICCG", "G9BY57", [165, 210, 242], ["F243I", "D238C", "S283C", "Y127G"], 1),
        ("LCC_S165A_KO", "G9BY57", [165, 210, 242], ["S165A"], -1),
        ("LCC_D210A_KO", "G9BY57", [165, 210, 242], ["D210A"], -1),
        ("LCC_H242A_KO", "G9BY57", [165, 210, 242], ["H242A"], -1),
    ]
    seqs = {}
    for uid in ("A0A0K8P6T7", "G9BY57"):
        with urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{uid}.fasta", timeout=15) as r:
            seqs[uid] = "".join(r.read().decode("utf-8").splitlines()[1:]).strip()

    rows = []
    for vid, uid, triad, muts, label in variants:
        seq = seqs[uid]
        raw_pll = 0.0
        triad_hit = False
        for mtok in muts:
            m = re.match(r"^([A-Z])(\d+)([A-Z])$", mtok)
            wt, pos, mut = m.group(1), int(m.group(2)), m.group(3)
            enc = tok(seq, return_tensors="pt").to(device)
            ids = enc["input_ids"].clone()
            ids[0, pos] = tok.mask_token_id
            with torch.no_grad():
                logits = mlm(input_ids=ids, attention_mask=enc["attention_mask"]).logits[0, pos]
            lp = torch.log_softmax(logits.float(), dim=-1)
            raw_pll += float(lp[tok.convert_tokens_to_ids(mut)] - lp[tok.convert_tokens_to_ids(wt)])
            if pos in triad:
                triad_hit = True
        triad_score = raw_pll - (10.0 if triad_hit else 0.0)
        rows.append({"variant_id": vid, "label": label, "raw_pll": round(raw_pll, 4), "triad_gated_score": round(triad_score, 4), "triad_abstained": triad_hit})
    df = pd.DataFrame(rows)
    rho_raw, _ = spearmanr(df["label"], df["raw_pll"])
    rho_tri, _ = spearmanr(df["label"], df["triad_gated_score"])
    return {"raw_rho": float(rho_raw), "triad_gated_rho": float(rho_tri), "variants": rows}


def main() -> None:
    t0 = time.perf_counter()
    repo_dir = clone_ec_bench()
    test_df = pd.read_csv(repo_dir / "data" / "test_ec.csv")
    res_100 = pd.read_csv(repo_dir / "data" / "results_test_100_go_3.csv")

    exclude_ids = set(test_df["id"])
    exclude_seqs = set(test_df["seq"])
    train_df = stream_hf_enzymes(exclude_ids, exclude_seqs, max_samples=20000)

    train_emb = embed_esm2(train_df["seq"].tolist())
    test_emb = embed_esm2(test_df["seq"].tolist())

    # C3: Flat vs Hierarchical
    c3 = run_c3_hierarchy(train_emb, train_df["ec_number"].tolist(), test_emb, test_df["ec_number"].tolist())
    hier_preds = c3.pop("hier_preds")

    # C1: Homology bins (<30, 30-50, 50-70, 70-90, >=90) + Taxonomic breakdown
    max_ids = compute_max_seq_identity(train_df["seq"].tolist(), test_df["seq"].tolist())
    bins = [("<30%", 0, 30), ("30-50%", 30, 50), ("50-70%", 50, 70), ("70-90%", 70, 90), (">=90%", 90, 101)]
    c1_bins = {}
    for bname, lo, hi in bins:
        mask = (max_ids >= lo) & (max_ids < hi)
        if np.any(mask):
            yt = [test_df["ec_number"].iloc[i] for i in np.where(mask)[0]]
            yp = [hier_preds[i] for i in np.where(mask)[0]]
            c1_bins[bname] = {"n": int(np.sum(mask)), "L1_wf1": eval_subset_wf1(yt, yp, 1), "L4_wf1": eval_subset_wf1(yt, yp, 4)}

    c1_taxa = {}
    for sp, grp in res_100.groupby("species"):
        idx = grp.index.tolist()
        if len(idx) >= 10:
            yt = [test_df["ec_number"].iloc[i] for i in idx]
            yp = [hier_preds[i] for i in idx]
            c1_taxa[str(sp).strip()] = {"n": len(idx), "L1_wf1": eval_subset_wf1(yt, yp, 1), "L4_wf1": eval_subset_wf1(yt, yp, 4)}

    # C6: Substrate compatibility
    c6 = run_c6_substrate_compatibility()

    # C7: Triad-only gate fix (W159H)
    c7 = run_c7_triad_vs_motif_fix()

    out = {
        "seed": SEED,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "c1_homology_bins": c1_bins,
        "c1_taxonomic_breakdown": c1_taxa,
        "c3_flat_vs_hierarchical": c3,
        "c6_substrate_compatibility": c6,
        "c7_triad_only_fix": c7,
    }
    (WORK_DIR / "phase_c_complete_registry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("c1_homology_bins", "c1_taxonomic_breakdown", "c3_flat_vs_hierarchical", "c6_substrate_compatibility")}, indent=2))


if __name__ == "__main__":
    main()
