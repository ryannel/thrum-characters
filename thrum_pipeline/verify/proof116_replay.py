"""Independent replay of the archived proof/116-envelope band1 regression.

Reads archived `.cache/review116/band1/*.npz` and `.cache/review107/*` arrays
directly with NumPy/SciPy (zero imports from quarantined legacy modules) and
evaluates them through `thrum_pipeline.verify.geometry.evaluate_deformation_gate`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from ..contract import ROOT
from .geometry import DeformationGateReport, evaluate_deformation_gate

DEFAULT_REVIEW116_DIR = ROOT / ".cache" / "review116"
DEFAULT_REVIEW107_DIR = ROOT / ".cache" / "review107"


def is_proof116_cache_available(
    review116_dir: Path = DEFAULT_REVIEW116_DIR,
    review107_dir: Path = DEFAULT_REVIEW107_DIR,
    candidate: str = "band1",
) -> bool:
    cand_dir = Path(review116_dir) / candidate
    travel_dir = Path(review107_dir) / "travel6"
    if not (cand_dir / "result.json").is_file():
        return False
    if not (travel_dir / "travel.npz").is_file() or not (travel_dir / "operator.npz").is_file():
        return False
    try:
        meta = json.loads((cand_dir / "result.json").read_text(encoding="utf-8"))
        base = meta["seal"]["base"]
    except Exception:
        return False
    return (Path(review107_dir) / base / "bind.npz").is_file()


def replay_proof116_candidate(
    candidate: str = "band1",
    *,
    actions: tuple[str, ...] = ("aa", "bite", "smile"),
    review116_dir: Path = DEFAULT_REVIEW116_DIR,
    review107_dir: Path = DEFAULT_REVIEW107_DIR,
) -> dict[str, DeformationGateReport]:
    """Replay an archived proof/116 candidate on the travel6 lip cage.

    Evaluates incremental deformation from the reopened parent posed cage (`p`)
    to the candidate deformed cage (`p + op @ d_final`) across all skin
    triangles touched by the candidate's active lip vertices.
    """
    cand_dir = Path(review116_dir) / candidate
    meta = json.loads((cand_dir / "result.json").read_text(encoding="utf-8"))
    base = meta["seal"]["base"]

    travel_dir = Path(review107_dir) / "travel6"
    travel_json = json.loads((travel_dir / "travel.json").read_text(encoding="utf-8"))
    names: list[str] = travel_json["names"]
    m = np.load(travel_dir / "travel.npz")
    bind = np.load(Path(review107_dir) / base / "bind.npz")

    W_full = sparse.load_npz(travel_dir / "operator.npz")
    W = W_full[:, bind["indices"]]
    op = sparse.block_diag(
        [
            W,
            sparse.eye(len(m["tongue"]), format="csr"),
            sparse.csr_matrix((len(m["teeth"]), 0)),
        ],
        format="csr",
    )

    active = np.asarray(bind["active"], dtype=float) > 0.0
    skin_tris = np.asarray(m["tri"][m["part"] == 1], dtype=int)
    changed = (np.abs(op) @ active.astype(float)) > 1.0e-7
    active_skin_tris = skin_tris[changed[skin_tris].any(axis=1)]

    dental = np.asarray(bind["dental"], dtype=float)
    shape = np.asarray(bind["shape"], dtype=float)
    coeff = np.asarray(bind["coeff"], dtype=float)
    teeth_idx = np.asarray(m["teeth"], dtype=int)
    moving_teeth = np.asarray(m["moving"], dtype=bool)
    rest = np.asarray(m["rest"], dtype=float)
    base_d = np.asarray(m["d"], dtype=float)
    base_R = np.asarray(m["R"], dtype=float)

    reports: dict[str, DeformationGateReport] = {}
    for action in actions:
        cand_path = cand_dir / f"{action}.npz"
        if not cand_path.is_file():
            continue
        state_idx = names.index(f"target/{action}")
        parent = rest + base_d[state_idx]
        parent[teeth_idx[~moving_teeth]] += dental[~moving_teeth]
        parent[teeth_idx[moving_teeth]] += dental[moving_teeth] @ base_R[state_idx]
        a = coeff[state_idx]
        base_soft = (a @ shape.reshape(len(a), -1)).reshape(-1, 3)
        parent = parent + op @ base_soft

        cand_d = np.asarray(np.load(cand_path)["d"], dtype=float)[-1]
        deformed = parent + op @ cand_d

        # Proof/116 cages are stored in millimetres; scale to metres for contract parity
        # (stretch and normal dots are scale-invariant, so metres keeps conventions consistent).
        reports[action] = evaluate_deformation_gate(
            parent * 1.0e-3,
            deformed * 1.0e-3,
            active_skin_tris,
            region="lip",
            stage=f"proof116_{candidate}_{action}",
        )
    if not reports:
        raise FileNotFoundError(f"No archived action .npz files found in {cand_dir}")
    return reports
