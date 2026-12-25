"""Restore a local surface gradient using a same-gesture, pre-edit witness."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from harness.surface_response import gradient
from inspection.face_orientation import compare


def restore(observed, reference, skin, mobile, *, strength=10.0, smooth=0.5):
    """Match high-risk tangent changes, with a smooth exit across the boundary.

    The zero order term penalizes movement from the edited identity.
    Thus copying the reference's position is never the objective.
    """
    if (
        mobile.dtype != bool
        or mobile.shape != (len(reference),)
        or not mobile.any()
        or not np.isfinite([strength, smooth]).all()
        or strength <= 0.0
        or smooth < 0.0
    ):
        raise ValueError("Check repair support")
    faces = skin[mobile[skin].all(1)]
    info = compare(reference, observed, faces)
    w = np.maximum(
        np.clip((0.85 - info.normal_cosine) / 0.65, 0.0, 1.0),
        np.clip((0.63 - info.area_ratio) / 0.45, 0.0, 1.0),
    )
    out = np.zeros_like(reference, dtype=float)
    if not w.any():
        return out
    d = gradient(reference, faces)
    W = sparse.diags(np.repeat(w, 2))
    A = W @ d[:, mobile]
    lap = gradient(reference, skin[mobile[skin].any(1)])[:, mobile]
    G = sparse.eye(mobile.sum()) + strength * (A.T @ A) + smooth * (lap.T @ lap)
    out[mobile] = splu(G.tocsc()).solve(
        strength * (A.T @ (W @ (d @ (reference - observed))))
    )
    return out
