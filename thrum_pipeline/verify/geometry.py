"""Independent geometric verification and regression gates.

Enforces finite arrays, valid integer triangle indexing, region-explicit
stretch/compression/area-collapse bounds, oriented normal checks (global or
per-triangle transported reference frames), rigid joint rotation error, and
all-vertex dense reload fidelity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..contract import load_contract


def _require_finite_vertices(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=float)
    if out.ndim != 2 or out.shape[1] != 3 or len(out) == 0:
        raise ValueError(f"{name} must have non-empty shape (N, 3), got {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains NaN or Inf values")
    return out


def _require_triangles(tri: Any, vertex_count: int) -> np.ndarray:
    arr = np.asarray(tri)
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"triangles must have integer dtype, got {arr.dtype}")
    arr = arr.astype(int, copy=False)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        raise ValueError(f"triangles must have non-empty shape (M, 3), got {arr.shape}")
    if arr.min() < 0 or arr.max() >= vertex_count:
        raise ValueError("triangle vertex indices out of bounds")
    if np.any((arr[:, 0] == arr[:, 1]) | (arr[:, 1] == arr[:, 2]) | (arr[:, 0] == arr[:, 2])):
        raise ValueError("triangles contain repeated vertex indices")
    return arr


def _require_rotation(rot: Any, name: str = "rotation") -> np.ndarray:
    r = np.asarray(rot, dtype=float)
    if r.shape != (3, 3) or not np.isfinite(r).all():
        raise ValueError(f"{name} must be a finite (3, 3) matrix")
    if not np.allclose(r.T @ r, np.eye(3), atol=1.0e-5, rtol=0.0):
        raise ValueError(f"{name} is not orthogonal")
    if abs(float(np.linalg.det(r)) - 1.0) > 1.0e-4:
        raise ValueError(f"{name} must be a proper rotation (det == +1)")
    return r


def _norm(v: np.ndarray) -> np.ndarray:
    return np.linalg.norm(v, axis=-1)


def _triangle_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    u, v, w = vertices[triangles].transpose(1, 0, 2)
    cross = np.cross(v - u, w - u)
    mag = _norm(cross)
    if not np.isfinite(mag).all() or np.min(mag) < 1.0e-12:
        raise ValueError("Degenerate or non-finite triangle encountered during normal calculation")
    return cross / mag[:, None]


def resolve_region_class(region: str, contract: dict[str, Any] | None = None) -> str:
    """Map an explicit canonical region ID to its verification class ('facial' or 'body').

    Raises ValueError on unknown region names so mislabelled facial regions
    (e.g. 'mouth') can never silently fall back to looser body limits.
    """
    if not isinstance(region, str) or not region.strip():
        raise ValueError("region must be a non-empty canonical region ID")
    cfg = contract if contract is not None else load_contract()
    table = cfg["region_classes"]
    key = region.strip().lower()
    if key not in table:
        raise ValueError(
            f"Unknown region '{region}'. Must be one of: {sorted(table)}"
        )
    return str(table[key])


def principal_stretch(
    rest: np.ndarray,
    deformed: np.ndarray,
    triangles: np.ndarray,
) -> np.ndarray:
    """Return [min_stretch, max_stretch, area_ratio] per triangle.

    Invariant under rigid motion. Rejects NaN/Inf and degenerate rest triangles.
    """
    base = _require_finite_vertices(rest, "rest")
    curr = _require_finite_vertices(deformed, "deformed")
    if base.shape != curr.shape:
        raise ValueError("rest and deformed must share (N, 3) shape")
    tri = _require_triangles(triangles, len(base))

    u, v, w = base[tri].transpose(1, 0, 2)
    a, b, c = curr[tri].transpose(1, 0, 2)
    h = _norm(v - u)
    x = _norm(np.cross(v - u, w - u))
    if np.min(x) < 1.0e-9 or np.min(h) < 1.0e-8:
        raise ValueError("Degenerate triangle in rest mesh")

    g = np.sum((w - u) * (v - u), axis=1) / (h**2)
    p = (b - a) / h[:, None]
    q = ((c - a) - (b - a) * g[:, None]) * (h / x)[:, None]

    aa = np.sum(p * p, axis=1)
    bb = np.sum(p * q, axis=1)
    cc = np.sum(q * q, axis=1)
    hi = np.sqrt(np.maximum(0.0, 0.5 * (aa + cc + np.hypot(aa - cc, 2.0 * bb))))
    area = _norm(np.cross(p, q))
    lo = area / np.maximum(hi, 1.0e-12)
    out = np.column_stack([lo, hi, area])
    if not np.isfinite(out).all():
        raise ValueError("Computed non-finite stretch values")
    return out


def normal_orientation_dots(
    rest: np.ndarray,
    deformed: np.ndarray,
    triangles: np.ndarray,
    *,
    rigid_rotation: np.ndarray | None = None,
    local_rotations: np.ndarray | None = None,
) -> np.ndarray:
    """Dot product between expected rest normals and deformed triangle normals.

    Pass either a global rigid_rotation (3, 3) or per-triangle local_rotations
    (M, 3, 3) when evaluating local tissue deformation over articulated joints.
    """
    base = _require_finite_vertices(rest, "rest")
    curr = _require_finite_vertices(deformed, "deformed")
    if base.shape != curr.shape:
        raise ValueError("rest and deformed must share (N, 3) shape")
    tri = _require_triangles(triangles, len(base))
    if rigid_rotation is not None and local_rotations is not None:
        raise ValueError("Provide at most one of rigid_rotation or local_rotations")

    n_rest = _triangle_normals(base, tri)
    if rigid_rotation is not None:
        r = _require_rotation(rigid_rotation, "rigid_rotation")
        n_rest = n_rest @ r.T
    elif local_rotations is not None:
        rots = np.asarray(local_rotations, dtype=float)
        if rots.shape != (len(tri), 3, 3) or not np.isfinite(rots).all():
            raise ValueError(f"local_rotations must be finite with shape ({len(tri)}, 3, 3)")
        ortho = np.einsum("mij,mkj->mik", rots, rots)
        if not np.allclose(ortho, np.eye(3)[None], atol=1.0e-4, rtol=0.0):
            raise ValueError("local_rotations contains non-orthogonal matrices")
        dets = np.linalg.det(rots)
        if np.any(np.abs(dets - 1.0) > 1.0e-3):
            raise ValueError("local_rotations contains improper rotations")
        n_rest = np.einsum("mij,mj->mi", rots, n_rest)

    n_def = _triangle_normals(curr, tri)
    dots = np.sum(n_rest * n_def, axis=1)
    if not np.isfinite(dots).all():
        raise ValueError("Computed non-finite normal orientation dots")
    return dots


def rigid_joint_error_mm(
    rest: np.ndarray,
    posed: np.ndarray,
    pivot: np.ndarray,
    rotation: np.ndarray,
) -> float:
    """Maximum point error (mm) against exact rigid rotation about a rest pivot."""
    a = _require_finite_vertices(rest, "rest")
    b = _require_finite_vertices(posed, "posed")
    if a.shape != b.shape:
        raise ValueError("rest and posed must share (N, 3) shape")
    c = np.asarray(pivot, dtype=float)
    if c.shape != (3,) or not np.isfinite(c).all():
        raise ValueError("pivot must be a finite (3,) vector")
    r = _require_rotation(rotation, "rotation")
    err_m = _norm((a - c) @ r.T + c - b).max()
    return float(err_m * 1000.0)


def dense_reload_error_mm(reference: np.ndarray, reloaded: np.ndarray) -> dict[str, float]:
    """All-vertex dense reload discrepancy in millimetres (p50, p99, peak)."""
    ref = _require_finite_vertices(reference, "reference")
    rel = _require_finite_vertices(reloaded, "reloaded")
    if ref.shape != rel.shape:
        raise ValueError("reference and reloaded must share (N, 3) shape in metres")
    err_mm = _norm(rel - ref) * 1000.0
    return {
        "p50_mm": float(np.percentile(err_mm, 50)),
        "p99_mm": float(np.percentile(err_mm, 99)),
        "peak_mm": float(err_mm.max()),
        "vertex_count": int(len(ref)),
    }


@dataclass(frozen=True)
class DeformationGateReport:
    region: str
    region_class: str
    stage: str
    passed: bool
    max_stretch: float
    min_stretch: float
    min_area_ratio: float
    min_normal_dot: float
    inverted_triangles: int
    stretch_limit: float
    min_stretch_limit: float
    min_area_limit: float
    reasons: tuple[str, ...]


def evaluate_deformation_gate(
    rest: np.ndarray,
    deformed: np.ndarray,
    triangles: np.ndarray,
    *,
    region: str,
    stage: str = "cage",
    max_stretch_limit: float | None = None,
    min_stretch_limit: float | None = None,
    min_area_limit: float | None = None,
    min_normal_dot_limit: float | None = None,
    rigid_rotation: np.ndarray | None = None,
    local_rotations: np.ndarray | None = None,
) -> DeformationGateReport:
    """Evaluate a deformation candidate against explicit region/stage limits."""
    contract = load_contract()
    region_class = resolve_region_class(region, contract=contract)
    limits = contract["verification_thresholds"][region_class]

    hi_lim = float(limits["max_stretch"] if max_stretch_limit is None else max_stretch_limit)
    lo_lim = float(limits["min_stretch"] if min_stretch_limit is None else min_stretch_limit)
    area_lim = float(limits["min_area_ratio"] if min_area_limit is None else min_area_limit)
    dot_lim = float(limits["min_normal_dot"] if min_normal_dot_limit is None else min_normal_dot_limit)

    s = principal_stretch(rest, deformed, triangles)
    dots = normal_orientation_dots(
        rest,
        deformed,
        triangles,
        rigid_rotation=rigid_rotation,
        local_rotations=local_rotations,
    )
    min_s = float(s[:, 0].min())
    max_s = float(s[:, 1].max())
    min_area = float(s[:, 2].min())
    min_dot = float(dots.min())
    inverted = int(np.sum(dots <= dot_lim))

    reasons: list[str] = []
    if max_s > hi_lim:
        reasons.append(f"{region}/{stage} max stretch {max_s:.3f}x exceeds {hi_lim:.3f}x")
    if min_s < lo_lim:
        reasons.append(f"{region}/{stage} min stretch {min_s:.4f}x below {lo_lim:.3f}x")
    if min_area < area_lim:
        reasons.append(f"{region}/{stage} min area ratio {min_area:.4f}x below {area_lim:.3f}x")
    if inverted > 0:
        reasons.append(
            f"{region}/{stage} has {inverted} inverted/collapsed triangles (min normal dot {min_dot:.4f})"
        )

    return DeformationGateReport(
        region=region,
        region_class=region_class,
        stage=stage,
        passed=len(reasons) == 0,
        max_stretch=max_s,
        min_stretch=min_s,
        min_area_ratio=min_area,
        min_normal_dot=min_dot,
        inverted_triangles=inverted,
        stretch_limit=hi_lim,
        min_stretch_limit=lo_lim,
        min_area_limit=area_lim,
        reasons=tuple(reasons),
    )


def build_proof116_regression_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic fixture reproducing the proof/116-envelope band1 failure mode.

    In proof/116-envelope, candidate `band1` passed endpoint image and contact
    checks while reaching ~2.96x incremental tangent stretch and a negative
    oriented normal dot on the lip cage. Any verification gate must reject this.
    """
    rest = np.array(
        [
            [0.000, 0.000, 0.000],
            [0.010, 0.000, 0.000],
            [0.005, 0.010, 0.000],
            [0.015, 0.010, 0.000],
        ],
        dtype=float,
    )
    triangles = np.array([[0, 1, 2], [1, 3, 2]], dtype=int)
    deformed = np.array(
        [
            [0.000, 0.000, 0.000],
            [0.0296, 0.000, 0.000],
            [0.0148, 0.010, 0.000],
            [0.0040, -0.012, 0.000],
        ],
        dtype=float,
    )
    return rest, deformed, triangles


def evaluate_reload_gate(reference: np.ndarray, reloaded: np.ndarray) -> dict[str, Any]:
    thresholds = load_contract()["verification_thresholds"]
    metrics = dense_reload_error_mm(reference, reloaded)
    reasons: list[str] = []
    if metrics["p99_mm"] > float(thresholds["dense_reload_p99_mm"]):
        reasons.append(
            f"p99 reload error {metrics['p99_mm']:.3f} mm exceeds {thresholds['dense_reload_p99_mm']} mm"
        )
    if metrics["peak_mm"] > float(thresholds["dense_reload_peak_mm"]):
        reasons.append(
            f"peak reload error {metrics['peak_mm']:.3f} mm exceeds {thresholds['dense_reload_peak_mm']} mm"
        )
    return {**metrics, "passed": len(reasons) == 0, "reasons": reasons}
