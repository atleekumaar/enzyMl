"""Substrate Specificity & Enzyme-Substrate Compatibility Utilities (Gap C6)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SubstrateSpec:
    name: str
    smiles: str
    is_pet_related: int


CURATED_SUBSTRATES: tuple[SubstrateSpec, ...] = (
    SubstrateSpec("BHET (bis(2-hydroxyethyl) terephthalate)", "OCCOC(=O)c1ccc(C(=O)OCCO)cc1", 1),
    SubstrateSpec("MHET (mono(2-hydroxyethyl) terephthalate)", "OCCOC(=O)c1ccc(C(=O)O)cc1", 1),
    SubstrateSpec("Terephthalic acid (TPA)", "O=C(O)c1ccc(C(=O)O)cc1", 1),
    SubstrateSpec("p-Nitrophenyl butyrate (general ester)", "CCCC(=O)Oc1ccc([N+](=O)[O-])cc1", 0),
    SubstrateSpec("Triacetin (triglyceride control)", "CC(=O)OCC(COC(C)=O)OC(C)=O", 0),
)


def combine_enzyme_substrate_features(enz_emb: np.ndarray, sub_fp: np.ndarray) -> np.ndarray:
    """Concatenate L2-normalized enzyme embedding and substrate fingerprint."""
    e_norm = enz_emb / np.linalg.norm(enz_emb, axis=-1, keepdims=True).clip(min=1e-9)
    s_norm = sub_fp / np.linalg.norm(sub_fp, axis=-1, keepdims=True).clip(min=1e-9)
    return np.hstack([e_norm, s_norm])
