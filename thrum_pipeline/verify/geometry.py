"""Independent geometric verification and regression gates.

Measures region-specific principal tangent stretches, oriented normal
alignment, rigid joint rotation error, and all-vertex dense reload fidelity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..contract import load_contract


def _norm(v: np.ndarray) -> np.ndarray:
    return np.linalg.norm(v, axis=-1)


def _triangle_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    u, v, w = vertices[triangles].astype(float).transpose(1, 0, 2)
    cross = np.cross(v - u, w - u)
    mag = _norm(cross)
    if np.min(mag) < 1.0e-12:
        raise ValueError("Degenerate triangle encountered during normal calculation")
    return cross / mag[:, None]


def principal_stretch(
    rest: np.ndarray,
    deformed: np.ndarray,
    triangles: np.ndarray,
) -> np.ndarray:
    """Return [min_stretch, max_stretch, area_ratio] per triangle.

    Invariant under rigid motion. Extracted cleanly from inspection/dynamics.py.
    """
    base = np.asarray(rest, dtype=float)
    curr = np.asarray(deformed, dtype=float)
    tri = np.asarray(triangles, dtype=int)
    if base.shape != curr.shape or base.ndim != 2 or base.shape[1] != 3:
        raise ValueError("rest and deformed must share (N, 3) shape")
    if tri.ndim != 2 or tri.shape[1] != 3 or len(tri) == 0:
        raise ValueError("triangles must have shape (M, 3)")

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
    hi = np.sqrt(0.5 * (aa + cc + np.hypot(aa - cc, 2.0 * bb)))
    area = _norm(np.cross(p, q))
    lo = area / np.maximum(hi, 1.0e-10)
    return np.column_stack([lo, hi, area])


def normal_orientation_dots(
    rest: np.ndarray,
    deformed: np.ndarray,
    triangles: np.ndarray,
    *,
    rigid_rotation: np.ndarray | None = None,
) -> np.ndarray:
    """Dot product between expected rest normals and deformed triangle normals.

    Pass rigid_rotation (3, 3) when evaluating local tissue deformation on top
    of a known bone rotation so pure rigid turns are not flagged as flips.
    """
    n_rest = _triangle_normals(np.asarray(rest, dtype=float), np.asarray(triangles, dtype=int))
    if rigid_rotation is not None:
        r = np.asarray(rigid_rotation, dtype=float)
        if r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=1.0e-5):
            raise ValueError("rigid_rotation must be a valid 3x3 rotation matrix")
        n_rest = n_rest @ r.T
    n_def = _triangle_normals(np.asarray(deformed, dtype=float), np.asarray(triangles, dtype=int))
    return np.sum(n_rest * n_def, axis=1)


def rigid_joint_error_mm(
    rest: np.ndarray,
    posed: np.ndarray,
    pivot: np.ndarray,
    rotation: np.ndarray,
) -> float:
    """Maximum point error (mm) against exact rigid rotation about a rest pivot."""
    a, b, c, r = (np.asarray(x, dtype=float) for x in (rest, posed, pivot, rotation))
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or a.shape != b.shape
        or c.shape != (3,)
        or r.shape != (3, 3)
        or not np.allclose(r.T @ r, np.eye(3), atol=1.0e-5)
        or np.linalg.det(r) <= 0.0
    ):
        raise ValueError("Invalid rigid joint check inputs")
    err_m = _norm((a - c) @ r.T + c - b).max()
    return float(err_m * 1000.0)


def dense_reload_error_mm(reference: np.ndarray, reloaded: np.ndarray) -> dict[str, float]:
    """All-vertex dense reload discrepancy in millimetres (p50, p99, peak)."""
    ref = np.asarray(reference, dtype=float)
    rel = np.asarray(reloaded, dtype=float)
    if ref.shape != rel.shape or ref.ndim != 2 or ref.shape[1] != 3:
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
    stage: str
    passed: bool
    max_stretch: float
    min_stretch: float
    min_normal_dot: float
    inverted_triangles: int
    stretch_limit: float
    reasons: tuple[str, ...]


def evaluate_deformation_gate(
    rest: np.ndarray,
    deformed: np.ndarray,
    triangles: np.ndarray,
    *,
    region: str,
    stage: str = "cage",
    max_stretch_limit: float | None = None,
    min_normal_dot_limit: float | None = None,
    rigid_rotation: np.ndarray | None = None,
) -> DeformationGateReport:
    """Evaluate a deformation candidate against explicit region/stage limits."""
    thresholds = load_contract()["verification_thresholds"]
    if max_stretch_limit is None:
        max_stretch_limit = (
            float(thresholds["facial_max_stretch"])
            if region.startswith("face") or region.startswith("lip") or region.startswith("lid")
            else float(thresholds["body_joint_max_stretch"])
        )
    if min_normal_dot_limit is None:
        min_normal_dot_limit = float(thresholds["min_normal_dot"])

    s = principal_stretch(rest, deformed, triangles)
    dots = normal_orientation_dots(rest, deformed, triangles, rigid_rotation=rigid_rotation)
    max_s = float(s[:, 1].max())
    min_s = float(s[:, 0].min())
    min_dot = float(dots.min())
    inverted = int(np.sum(dots <= min_normal_dot_limit))

    reasons: list[str] = []
    if max_s > max_stretch_limit:
        reasons.append(
            f"{region}/{stage} max tangent stretch {max_s:.3f}x exceeds limit {max_stretch_limit:.3f}x"
        )
    if inverted > 0:
        reasons.append(
            f"{region}/{stage} has {inverted} inverted/collapsed triangles (min normal dot {min_dot:.4f})"
        )

    return DeformationGateReport(
        region=region,
        stage=stage,
        passed=len(reasons) == 0,
        max_stretch=max_s,
        min_stretch=min_s,
        min_normal_dot=min_dot,
        inverted_triangles=inverted,
        stretch_limit=max_stretch_limit,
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
    # Stretch first triangle ~2.96x along X and fold second triangle across edge
    # so its oriented normal flips negative (reproducing band1's collapse).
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
