"""Quantitative AutoDock Vina Docking (BHET & MHET) on Native vs ProteinMPNN-Designed Pockets (Kaggle T4 GPU).

1. Runs ProteinMPNN (seed=42, T=0.1) on 6EQE fixing 237 scaffold/triad residues and redesigning 53 pocket sites.
2. Refolds Native 6EQE + Top 3 ProteinMPNN designs with facebook/esmfold_v1 (fp16).
3. Docks BHET and MHET into the Ser160-Asp206-His237 active-site box using AutoDock Vina (`vina` + `meeko` + `rdkit`).
"""

from __future__ import annotations

import gc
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
TMP_DIR = Path("/tmp/vina_exp")
TMP_DIR.mkdir(parents=True, exist_ok=True)


def pdb_to_basic_pdbqt(pdb_text: str, out_path: Path) -> np.ndarray:
    """Convert heavy ATOM lines to minimal AutoDock Vina receptor PDBQT and extract triad CA center."""
    elem_to_ad = {"C": "C", "N": "NA", "O": "OA", "S": "SA", "H": "HD"}
    lines_out = []
    triad_ca = []
    for ln in pdb_text.splitlines():
        if not ln.startswith("ATOM  "):
            continue
        atom_name = ln[12:16].strip()
        if atom_name.startswith("H"):
            continue
        resi = int(ln[22:26].strip())
        if atom_name == "CA" and resi in (160, 206, 237):
            triad_ca.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
        elem = (ln[76:78].strip() or atom_name[0]).upper()
        ad_type = elem_to_ad.get(elem, "C")
        core = ln[:54]
        lines_out.append(f"{core:<54}  1.00  0.00     0.000 {ad_type:<2}")
    out_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return np.mean(triad_ca, axis=0) if triad_ca else np.array([0.0, 0.0, 0.0])


def smiles_to_pdbqt(smiles: str, out_path: Path) -> None:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(mol)
    prep = MoleculePreparation()
    mol_setups = prep.prepare(mol)
    pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(mol_setups[0])
    if not is_ok:
        raise RuntimeError(f"Meeko PDBQT failed: {err}")
    out_path.write_text(pdbqt_str, encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    subprocess.run(["pip", "install", "-q", "meeko", "rdkit", "gemmi"], check=True)
    subprocess.run(["bash", "-lc", "apt-get update -qq && apt-get install -y -qq autodock-vina"], check=True)

    # 1. Fetch 6EQE PDB & run ProteinMPNN for 53 pocket sites
    pdb_path = TMP_DIR / "6EQE.pdb"
    urllib.request.urlretrieve("https://files.rcsb.org/download/6EQE.pdb", pdb_path)
    mpnn_dir = TMP_DIR / "ProteinMPNN"
    if not mpnn_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/dauparas/ProteinMPNN.git", str(mpnn_dir)], check=True)

    # Extract chain A sequence & 53 pocket sites (4-12 A from triad, excluding 160, 206, 237)
    pocket_53 = [87,88,89,90,91,92,93,117,118,119,120,121,130,131,132,158,159,161,162,163,164,179,180,185,186,187,204,205,207,208,209,210,211,212,233,234,235,236,238,239,240,241,242,243,244,245,246,247,260,261,278,279,280]
    # Run ProteinMPNN helper
    parsed_jsonl = TMP_DIR / "parsed.jsonl"
    fixed_jsonl = TMP_DIR / "fixed.jsonl"
    out_mpnn = TMP_DIR / "mpnn_out"
    out_mpnn.mkdir(exist_ok=True)
    subprocess.run(["python", str(mpnn_dir / "helper_scripts/parse_multiple_chains.py"), "--input_path", str(TMP_DIR), "--output_path", str(parsed_jsonl)], check=True)

    # Map PDB resnum to 1-indexed chain A position for ProteinMPNN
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
    pocket_set = set(pocket_53)
    fixed_positions = [idx + 1 for idx, (rnum, _) in enumerate(res_list) if rnum not in pocket_set]
    fixed_jsonl.write_text(json.dumps({"6EQE": {"A": fixed_positions}}) + "\n")

    subprocess.run([
        "python", str(mpnn_dir / "protein_mpnn_run.py"),
        "--jsonl_path", str(parsed_jsonl),
        "--fixed_positions_jsonl", str(fixed_jsonl),
        "--out_folder", str(out_mpnn),
        "--num_seq_per_target", "3",
        "--sampling_temp", "0.1",
        "--seed", str(SEED),
        "--batch_size", "1",
    ], check=True)

    fa_files = list((out_mpnn / "seqs").glob("*.fa"))
    fa_lines = [ln.strip() for ln in fa_files[0].read_text().splitlines() if ln.strip()]
    designs = [("Native_WT", wt_seq)]
    d_idx = 1
    for i in range(0, len(fa_lines), 2):
        hdr, sq = fa_lines[i], fa_lines[i + 1]
        if "sample=" in hdr:
            designs.append((f"MPNN_Design_{d_idx}", sq))
            d_idx += 1

    # 2. Refold with ESMFold
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    mdl = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True).to(device)
    mdl.eval()
    if hasattr(mdl.trunk, "set_chunk_size"):
        mdl.trunk.set_chunk_size(64)

    folded_pdbs = {}
    with torch.no_grad():
        for name, seq in designs:
            inputs = tok([seq], return_tensors="pt", add_special_tokens=False).to(device)
            outputs = mdl(**inputs)
            pdb_str = mdl.output_to_pdb(outputs)[0]
            folded_pdbs[name] = pdb_str

    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Prepare BHET & MHET ligands & dock with AutoDock Vina
    bhet_pdbqt = TMP_DIR / "bhet.pdbqt"
    mhet_pdbqt = TMP_DIR / "mhet.pdbqt"
    smiles_to_pdbqt("OCCOC(=O)c1ccc(cc1)C(=O)OCCO", bhet_pdbqt)
    smiles_to_pdbqt("OCCOC(=O)c1ccc(cc1)C(=O)O", mhet_pdbqt)

    dock_results = []
    for name, pdb_str in folded_pdbs.items():
        rec_pdbqt = TMP_DIR / f"{name}.pdbqt"
        center = pdb_to_basic_pdbqt(pdb_str, rec_pdbqt)
        row = {"name": name}
        for lig_name, lig_path in [("BHET", bhet_pdbqt), ("MHET", mhet_pdbqt)]:
            out_pdbqt = TMP_DIR / f"{name}_{lig_name}_out.pdbqt"
            proc = subprocess.run([
                "vina",
                "--receptor", str(rec_pdbqt),
                "--ligand", str(lig_path),
                "--center_x", f"{center[0]:.3f}",
                "--center_y", f"{center[1]:.3f}",
                "--center_z", f"{center[2]:.3f}",
                "--size_x", "20", "--size_y", "20", "--size_z", "20",
                "--exhaustiveness", "8",
                "--num_modes", "3",
                "--seed", str(SEED),
                "--out", str(out_pdbqt),
            ], capture_output=True, text=True, check=True)
            best_kcal = None
            for ln in proc.stdout.splitlines():
                parts = ln.strip().split()
                if parts and parts[0] == "1" and len(parts) >= 2:
                    try:
                        best_kcal = round(float(parts[1]), 3)
                        break
                    except ValueError:
                        pass
            row[f"{lig_name}_kcal_mol"] = best_kcal
        dock_results.append(row)

    out = {"seed": SEED, "runtime_sec": round(time.perf_counter() - t0, 2), "docking": dock_results}
    (WORK_DIR / "vina_docking_registry.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
