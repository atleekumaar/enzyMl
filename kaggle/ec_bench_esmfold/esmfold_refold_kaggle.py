"""ESMFold Refolding Validation of ProteinMPNN IsPETase Pocket Designs on Kaggle T4 GPU.

1. Generates the exact ProteinMPNN (`v_48_020`, T=0.1, seed=42) IsPETase designs
   (53 pocket positions 4-12 A around Ser160-Asp206-His237, 237 fixed).
2. Refolds Native IsPETase + Top 3 ProteinMPNN designs using `facebook/esmfold_v1`.
3. Computes Kabsch-aligned Global CA-RMSD, Catalytic Triad CA-RMSD ([160, 206, 237]),
   Mean pLDDT, and Pocket pLDDT against the AlphaFold reference PDB (`A0A0K8P6T7`).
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
TMP_DIR = Path("/tmp/esmfold_exp")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def download_alphafold_pdb(uid: str, out_path: Path) -> Path:
    for ver in ("v6", "v4"):
        url = f"https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_{ver}.pdb"
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                out_path.write_bytes(resp.read())
            return out_path
        except Exception:
            continue
    raise RuntimeError(f"Could not fetch AlphaFold PDB for {uid}")


def parse_ca(pdb_text: str) -> tuple[np.ndarray, np.ndarray]:
    coords, plddt = [], []
    for ln in pdb_text.splitlines():
        if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
            coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            plddt.append(float(ln[60:66]) if len(ln) >= 66 and ln[60:66].strip() else 0.0)
    return np.asarray(coords, dtype=np.float64), np.asarray(plddt, dtype=np.float64)


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Compute optimal rigid-body CA-RMSD between P and Q (N x 3)."""
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    aligned = Pc @ R.T
    return float(np.sqrt(np.mean(np.sum((aligned - Qc) ** 2, axis=1))))


def generate_mpnn_designs(pdb_path: Path, cat_positions_1based: list[int]) -> tuple[list[dict], list[int]]:
    mpnn_dir = TMP_DIR / "ProteinMPNN"
    if not mpnn_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/dauparas/ProteinMPNN.git", str(mpnn_dir)], check=True)
    out_dir = TMP_DIR / "mpnn_out"
    out_dir.mkdir(exist_ok=True)

    ref_ca, _ = parse_ca(pdb_path.read_text())
    cat_ca = ref_ca[[p - 1 for p in cat_positions_1based]]
    design_pos, fixed_pos = [], []
    for i in range(len(ref_ca)):
        p1 = i + 1
        d = float(np.min(np.linalg.norm(cat_ca - ref_ca[i][None, :], axis=1)))
        if p1 not in cat_positions_1based and 4.0 <= d <= 12.0:
            design_pos.append(p1)
        else:
            fixed_pos.append(p1)

    parsed_jsonl = out_dir / "parsed.jsonl"
    fixed_jsonl = out_dir / "fixed.jsonl"
    subprocess.run(["python", str(mpnn_dir / "helper_scripts/parse_multiple_chains.py"), "--input_path", str(pdb_path.parent), "--output_path", str(parsed_jsonl)], check=True)
    subprocess.run(["python", str(mpnn_dir / "helper_scripts/make_fixed_positions_dict.py"), "--input_path", str(parsed_jsonl), "--output_path", str(fixed_jsonl), "--chain_list", "A", "--position_list", " ".join(map(str, fixed_pos))], check=True)
    subprocess.run(["python", str(mpnn_dir / "protein_mpnn_run.py"), "--jsonl_path", str(parsed_jsonl), "--fixed_positions_jsonl", str(fixed_jsonl), "--out_folder", str(out_dir), "--num_seq_per_target", "4", "--sampling_temp", "0.1", "--seed", str(SEED), "--batch_size", "1"], check=True)

    fa_files = list((out_dir / "seqs").glob("*.fa"))
    lines = fa_files[0].read_text().splitlines()
    seqs = []
    for i in range(0, len(lines), 2):
        seqs.append({"name": "native" if i == 0 else f"design_{i // 2}", "header": lines[i], "seq": lines[i + 1].strip()})
    return seqs, design_pos


def main() -> None:
    t0 = time.perf_counter()
    pdb_dir = TMP_DIR / "pdbs"
    pdb_dir.mkdir(exist_ok=True)
    ref_pdb = download_alphafold_pdb("A0A0K8P6T7", pdb_dir / "A0A0K8P6T7.pdb")
    ref_ca, _ = parse_ca(ref_pdb.read_text())
    cat_pos = [160, 206, 237]
    cat_idx = [p - 1 for p in cat_pos]

    seqs, design_pos = generate_mpnn_designs(ref_pdb, cat_pos)
    pocket_idx = [p - 1 for p in design_pos]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    mdl = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
    if device == "cuda":
        mdl = mdl.cuda()
        mdl.esm = mdl.esm.half()
    mdl.trunk.set_chunk_size(64)
    mdl.eval()

    results = []
    for item in seqs[:4]:  # native + top 3 designs
        inputs = tok([item["seq"]], return_tensors="pt", add_special_tokens=False)
        if device == "cuda":
            inputs = {k: v.cuda() for k, v in inputs.items()}
        with torch.no_grad():
            out = mdl(**inputs)
        pdb_str = mdl.output_to_pdb(out)[0]
        pred_ca, pred_plddt = parse_ca(pdb_str)
        global_rmsd = kabsch_rmsd(pred_ca, ref_ca)
        triad_rmsd = kabsch_rmsd(pred_ca[cat_idx], ref_ca[cat_idx])
        triad_ok = all(item["seq"][p - 1] == aa for p, aa in zip(cat_pos, ["S", "D", "H"]))
        results.append({
            "name": item["name"],
            "header": item["header"],
            "catalytic_triad_preserved": triad_ok,
            "global_ca_rmsd_a": round(global_rmsd, 3),
            "triad_ca_rmsd_a": round(triad_rmsd, 3),
            "mean_plddt": round(float(np.mean(pred_plddt)), 2),
            "pocket_plddt": round(float(np.mean(pred_plddt[pocket_idx])), 2),
        })

    registry = {
        "seed": SEED,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "model": "facebook/esmfold_v1",
        "reference_pdb": "AF-A0A0K8P6T7-F1",
        "refold_results": results,
    }
    (WORK_DIR / "esmfold_refold_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(json.dumps(registry, indent=2))


if __name__ == "__main__":
    main()
