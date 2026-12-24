"""An expression changes the original surface, not the camera or identity.

At paired material sites, fit reliable differences in normal gradients and
robustly aligned point-map depths. All distances on the character are in mm.
The ray correction preserves the front sample as depth changes.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from base import unit, ramp, normals
from raster import sample
from harness.stage import invert, apply
from harness.surface import adjacency, dot
from harness.elastic import limit_operator
from harness.facial_relief import guides, shield


@dataclass
class Sensor:
    normal: np.ndarray
    depths: np.ndarray
    valid: np.ndarray


def sensor(field, warp, points):
    native = apply(invert(warp), points)
    xy = (native + 0.5) * np.array(field["rgb"].shape[1::-1]) / field["size"] - 0.5
    R = warp[:, :2]
    n = sample(field["normal"], xy).astype(float)
    n[:, :2] = (n[:, :2] * [1, -1]) @ R.T / np.linalg.norm(R[0]) * [1, -1]
    strength = ramp(0.74, 0.96, sample(field["agreement"], xy)) * ramp(
        0.3, 0.72, n[:, 2]
    )
    z = np.array([sample(field[name], xy) for name in ("z", "z_flip")]).T
    return Sensor(unit(n), z, strength)


def linear_fit(x, y, w, cut=2.4):
    if (
        not (x.shape == y.shape == w.shape)
        or (w > 0).sum() < 8
        or not np.isfinite(x + y + w).all()
    ):
        raise ValueError("Check calibration points")
    weights = w.copy()
    X = np.column_stack([x, np.ones_like(x)])
    for _ in range(9):
        param = np.linalg.lstsq(X * weights[:, None], y * weights, rcond=None)[0]
        err = X @ param - y
        weights = w / np.sqrt(1 + (err / cut) ** 2)
    if np.linalg.matrix_rank(X[w > 0]) != 2:
        raise ValueError("Flat depth")
    return param


def relative(first, second, ref, stable):
    weights = first.valid * second.valid * stable
    if np.sum(weights > 0.1) < 24:
        raise ValueError("Insufficient independent skull sites")
    # Use the same skull on both sides, calibrating offset and scale of each
    # depth prediction separately. Ignore the actively deformed face.
    pairs = []
    records = []
    for a, b in zip(first.depths.T, second.depths.T):
        good = weights * (a > 0) * (b > 0)
        c0 = linear_fit(a, ref, good)
        c1 = linear_fit(b, ref, good)
        aligned = np.polyval(c1, b) - np.polyval(c0, a)
        if max(c0[0], c1[0]) >= 0:
            raise ValueError("Inverted portrait depth")
        aligned -= np.median(aligned[good > 0.1])
        pairs.append(aligned)
        records.append(
            dict(
                before=c0.tolist(),
                after=c1.tolist(),
                mad=float(np.median(abs(aligned[good > 0.1]))),
            )
        )
    x, y = pairs
    return np.clip(0.5 * (x + y), -12.0, 12.0), ramp(4.5, 0.9, abs(x - y)), records


def slopes(normal, p, a, b):
    # Edge dz implied by the measured normal and current tangential motion.
    direction = unit(normal[a] + normal[b])
    return -dot(direction[:, :2], p[b, :2] - p[a, :2]) / np.maximum(
        0.48, direction[:, 2]
    )


def carry(v, signal, weights, radius):
    """Continue exterior observations through thin neighbourhoods in 3D.

    A pair next to a fold has similar motion even if far apart along the
    mouth lining. Zero-weight samples supply no separate evidence.
    """
    from scipy.spatial import cKDTree

    if radius <= 0 or np.any(weights < 0) or not np.isfinite(signal + weights).all():
        raise ValueError("Check spatial support")
    seed = weights > 0.04
    if not seed.any():
        return np.zeros_like(signal)
    distances = cKDTree(v).sparse_distance_matrix(
        cKDTree(v[seed]), 3.3 * radius, output_type="coo_matrix"
    )
    distances.data = np.exp(-0.5 * (distances.data / radius) ** 2)
    total = distances @ weights[seed]
    return (distances @ (weights[seed] * signal[seed])) / (0.36 + total)


def solve(
    v,
    current,
    q,
    cam,
    eyes,
    f0,
    f1,
    M,
    maps=0.24,
    angles=0.68,
    weight=1.0,
    cap=4.8,
    radius=0.0,
):
    if maps < 0 or angles < 0 or not 0 <= weight <= 2 or cap <= 0:
        raise ValueError("Invalid surface controls")
    L = limit_operator(q, len(v))
    p0, p1 = L @ v, L @ current
    uv0, uv1 = cam.project(p0), cam.project(p1)
    first = sensor(f0, np.eye(2, 3), uv0[:, :2])
    second = sensor(f1, M, uv1[:, :2])
    n0 = normals(p0, q) @ cam.R.T
    n1 = normals(p1, q) @ cam.R.T
    facing = ramp(0.22, 0.7, np.minimum(n0[:, 2], n1[:, 2]))
    merits = first.valid * second.valid * facing * guides(v * 0.001, eyes)
    top = v[133]
    chin = v[747]
    level = p0[:, 1] - top[1]
    z = p0[:, 2] - top[2]
    surface = ramp(-72.0, -38.0, z) * ramp(chin[1] - 10.0, chin[1] + 13.0, p0[:, 1])
    support = surface * merits
    stable = ramp(22.0, 44.0, level) + ramp(56.0, 72.0, abs(p0[:, 0]))
    stable = (
        np.minimum(1.0, stable)
        * support
        * ramp(2.6, 0.64, np.linalg.norm(p1 - p0, axis=1))
    )
    measured, agreement, info = relative(first, second, uv0[:, 2], stable)
    active = surface * ramp(87.0, 53.0, level) * shield(v * 0.001, eyes, 1.8)
    # Propagate through a tissue neighbourhood but keep the oral cavity,
    # eyelid seals and far side of the cranium out of the system.
    w = active * support
    a, b, D = adjacency(q, len(v))
    before = p0 @ cam.R.T
    after = p1 @ cam.R.T
    length = np.linalg.norm(D @ p1, axis=1)
    desired = slopes(second.normal, after, a, b) - slopes(first.normal, before, a, b)
    actual = D @ (uv1[:, 2] - uv0[:, 2])
    h = np.minimum(w[a], w[b]) * angles
    g = np.clip(desired - actual, -1.7 * length, 1.7 * length)
    depth = measured - (uv1[:, 2] - uv0[:, 2])
    indices = np.flatnonzero(active > 0.01)
    selector = sparse.eye(len(v), format="csr")[:, indices]
    Q = L @ selector
    normal_eq = D @ Q
    edge_strength = 0.18 / np.maximum(length, 1.0) ** 0.84
    prior = np.sqrt(
        (0.06 + 1.6 * (1.0 - active) ** 3) ** 2 + (0.18 * (1.0 - merits)) ** 2
    )
    A = sparse.vstack(
        [
            sparse.diags(h) @ normal_eq,
            sparse.diags(w * maps * agreement) @ Q,
            sparse.diags(edge_strength) @ D @ selector,
            sparse.diags(0.091 / np.maximum(length, 1.0)) @ D @ selector,
            sparse.diags(prior) @ selector,
        ],
        format="csr",
    )
    rhs = np.r_[
        g * h,
        np.clip(depth, -7.0, 7.0) * w * maps * agreement,
        np.zeros(2 * len(a) + len(v)),
    ]
    sol = spsolve((A.T @ A).tocsc(), A.T @ rhs)
    dz = weight * cap * np.tanh((selector @ sol) / cap)
    if radius:
        dz = carry(current, dz, w, radius) * shield(v * 0.001, eyes, 1.35)
    pos = cam.project(current)
    pos[:, 2] += dz
    result = cam.back(pos) - current
    result[dz == 0] = 0
    signal = np.maximum(0.55, length)
    residual = (normal_eq @ dz[indices] - g) / signal

    def rms(x, y):
        return round(
            float(np.sqrt(np.sum((x * y) ** 2) / np.maximum(np.sum(y * y), 1.0e-6))), 4
        )

    d = L @ dz
    report = dict(
        gauges=info,
        anchors=int((stable > 0.1).sum()),
        sites=int((w > 0.2).sum()),
        rms_mm=rms(dz, w),
        range_mm=[float(dz.min()), float(dz.max())],
        depth_mm=[rms(depth, w * agreement), rms(depth - d, w * agreement)],
        gradient=[rms(g / signal, h), rms(residual, h)],
    )
    return result, report
