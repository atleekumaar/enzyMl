"""De Novo Sequence Scaffolding Keeping ONLY the Catalytic Triad Fixed (Kaggle T4 GPU).

1. Runs ProteinMPNN on 6EQE fixing ONLY the 3 catalytic triad residues (Ser160, Asp206, His237)
   and redesigning ALL remaining 260+ scaffold residues (true de novo sequence scaffold, <35% seq identity).
2. Refolds the de novo sequences with facebook/esmfold_v1 and measures:
   - Overall sequence identity vs. WT IsPETase
   - Mean pLDDT & Catalytic Triad pLDDT
   - Kabsch-aligned Catalytic Triad CA-RMSD (Ser160-Asp206-His237)
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, EsmForProteinFolding

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/denovo_exp")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    P_rot = Pc @ R.T
    return float(np.sqrt(np.mean(np.sum((P_rot - Qc) ** 2, axis=1))))


def main() -> None:
    t0 = time.perf_counter()
    pdb_path = TMP_DIR / "6EQE.pdb"
    urllib.request.urlretrieve("https://files.rcsb.org/download/6EQE.pdb", pdb_path)
    mpnn_dir = TMP_DIR / "ProteinMPNN"
    if not mpnn_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/dauparas/ProteinMPNN.git", str(mpnn_dir)], check=True)

    parsed_jsonl = TMP_DIR / "parsed.jsonl"
    fixed_jsonl = TMP_DIR / "fixed.jsonl"
    out_mpnn = TMP_DIR / "mpnn_out"
    out_mpnn.mkdir(exist_ok=True)
    subprocess.run(["python", str(mpnn_dir / "helper_scripts/parse_multiple_chains.py"), "--input_path", str(TMP_DIR), "--output_path", str(parsed_jsonl)], check=True)

    aa3to1 = {"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"}
    res_list = []
    seen_res = set()
    for ln in pdb_path.read_text().splitlines():
        if ln.startswith("ATOM  ") and ln[21] == "A" and ln[12:16].strip() == "CA":
            rnum = int(ln[22:26].strip())
            if rnum not in seen_res:
                seen_res.add(rnum)
                res_list.append((rnum, aa3to1.get(ln[17:20].strip(), "X")))
    wt_seq = "".join(aa for _, aa in res_list)
    triad_idx = [idx for idx, (rnum, _) in enumerate(res_list) if rnum in (160, 206, 237)]
    fixed_positions = [i + 1 for i in triad_idx]
    fixed_jsonl.write_text(json.dumps({"6EQE": {"A": fixed_positions}}) + "\n")

    subprocess.run([
        "python", str(mpnn_dir / "protein_mpnn_run.py"),
        "--jsonl_path", str(parsed_jsonl),
        "--fixed_positions_jsonl", str(fixed_jsonl),
        "--out_folder", str(out_mpnn),
        "--num_seq_per_target", "3",
        "--sampling_temp", "0.15",
        "--seed", str(SEED),
        "--batch_size", "1",
    ], check=True)

    fa_files = list((out_mpnn / "seqs").glob("*.fa"))
    fa_lines = [ln.strip() for ln in fa_files[0].read_text().splitlines() if ln.strip()]
    seqs = [("WT_IsPETase", wt_seq)]
    d_idx = 1
    for i in range(0, len(fa_lines), 2):
        hdr, sq = fa_lines[i], fa_lines[i + 1]
        if "sample=" in hdr:
            seqs.append((f"DeNovo_TriadScaffold_{d_idx}", sq))
            d_idx += 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    mdl = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True).to(device)
    mdl.eval()
    if hasattr(mdl.trunk, "set_chunk_size"):
        mdl.trunk.set_chunk_size(64)

    wt_triad_ca = None
    results = []
    with torch.no_grad():
        for name, seq in seqs:
            inputs = tok([seq], return_tensors="pt", add_special_tokens=False).to(device)
            out = mdl(**inputs)
            ca = out.positions[-1, 0, :, 1, :].float().cpu().numpy()
            plddt = out.plddt[0, :, 1].float().cpu().numpy()
            t_ca = ca[triad_idx]
            if wt_triad_ca is None:
                wt_triad_ca = t_ca
            rmsd = kabsch_rmsd(t_ca, wt_triad_ca)
            seq_id = float(sum(a == b for a, b in zip(seq, wt_seq)) / len(wt_seq))
            results.append({
                "name": name,
                "seq_len": len(seq),
                "seq_identity_vs_wt": round(seq_id, 4),
                "triad_preserved": all(seq[i] == wt_seq[i] for i in triad_idx),
                "mean_plddt": round(float(np.mean(plddt)), 4),
                "triad_plddt": round(float(np.mean(plddt[triad_idx])), 4),
                "triad_ca_rmsd_angstrom": round(rmsd, 4),
            })

    final = {"seed": SEED, "runtime_sec": round(time.perf_counter() - t0, 2), "n_fixed_triad": len(triad_idx), "designs": results}
    (WORK_DIR / "denovo_scaffold_registry.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
