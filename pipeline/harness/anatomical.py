"""Pull the *local* curvature of an anatomical guide onto another topology.

The rig, skin and coarse proportions stay with the recipient. Work in metres.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from base import unit, ramp, normals
from harness.surface import dot
from harness.fair import metric


def frame(axis, dorsal):
    """Orthonormal long axis and a projected second direction."""
    p = unit(np.array(axis, dtype=float))
    s = np.cross(p, dorsal)
    if np.linalg.norm(s) < 1e-7:
        raise ValueError("Bone frame needs two independent directions")
    r = unit(s)
    return np.stack((p, np.cross(r, p), r))


def transform(src, dst, hint=(0.0, 0.0, 1.0)):
    a, b = src
    x, y = dst
    A = frame(b - a, hint)
    B = frame(y - x, hint)
    length = np.linalg.norm(y - x) / np.linalg.norm(b - a)
    r = A.T @ np.diag([length, 1.0, 1.0]) @ B
    return r, x - a @ r


def transport(v, names, weights, joints, guide):
    """Initial pullback from articulation, blended on the recipient."""
    if len(names) != weights.shape[1] or weights.shape[0] != len(v):
        raise ValueError("Check skin weights")
    moves = np.zeros_like(v)
    total = np.zeros(len(v))
    for j, key in enumerate(names):
        if key not in guide:
            continue
        w = weights[:, j]
        use = w > 1.0e-6
        if not use.any():
            continue
        axis = (0.0, 1.0, 0.0) if key.endswith("Foot") else (0.0, 0.0, 1.0)
        r, t = transform(joints[key], guide[key], axis)
        moves[use] += w[use, None] * (v[use] @ r + t)
        total += w
    return np.where(
        (total > 1.0e-4)[:, None], moves / np.maximum(total, 1.0e-5)[:, None], v
    )


@dataclass
class Match:
    aligned: np.ndarray
    gap: np.ndarray
    confidence: np.ndarray
    log: list


def screened(L, mass, radius, anchor=1.0):
    if radius <= 0.0 or not np.isfinite(radius):
        raise ValueError("Check smoothing radius")
    weights = mass / radius**2
    lu = splu((L + sparse.diags(weights * anchor)).tocsc(), permc_spec="MMD_AT_PLUS_A")

    def solve(field):
        return lu.solve(
            weights[:, None] * field if field.ndim == 2 else weights * field
        )

    return solve


def correspond(v, q, seed, solid, sn, widths=(0.066, 0.038, 0.023), steps=5, pre=0.025):
    """Independent smooth mapping and high-frequency plane residual.

    A broad displacement field absorbs pose and size. The maps of this stage
    never go into the master. Only a small normal difference is eligible.
    """
    if len(solid) < 12 or sn.shape != solid.shape or not np.isfinite(sn).all():
        raise ValueError("Need oriented source samples")
    L, mass = metric(v, q)
    base = v + screened(L, mass, pre)(seed - v)
    tree = cKDTree(solid)
    current = base
    log = []
    for r in widths:
        S = screened(L, mass, r)
        for _ in range(steps):
            n = normals(current, q)
            dist, j = tree.query(current, k=3)
            surface = unit(sn[j].sum(1))
            delta = solid[j].mean(1) - current
            # Smooth through missing or grazing contact. Avoid changing the sign
            # of the projection or dragging the sample across a limb.
            ray = unit(0.33 * n + surface)
            d = dot(delta, ray)
            w = ramp(0.055, 0.014, dist[:, 0]) * ramp(0.12, 0.75, dot(n, surface))
            update = ray * (np.clip(d, -0.035, 0.035) * w)[:, None]
            current = base + S(current - base + update)
        log.append(
            dict(
                width=r, mm=np.percentile(abs(d) * 1e3, [50, 90, 99]).round(3).tolist()
            )
        )
    n = normals(current, q)
    dist, j = tree.query(current, k=12)
    projection = dot(sn[j], n[:, None])
    gap = dot(solid[j] - current[:, None], sn[j]) / np.maximum(0.4, projection)
    # Approximate the local surface by a smooth blend of tangent planes. In
    # a plane this gives its exact normal intersection, even for irregular samples.
    w = ramp(0.50, 0.88, projection) / (0.0000025 + dist**2)
    residual = (gap * w).sum(1) / np.maximum(1.0e-7, w.sum(1))
    sigma = np.sqrt(
        (w * (gap - residual[:, None]) ** 2).sum(1) / np.maximum(1.0e-7, w.sum(1))
    )
    trust = (
        ramp(0.013, 0.005, dist[:, 0])
        * ramp(0.003, 0.0007, sigma)
        * ramp(0.4, 0.85, projection[:, :4].mean(1))
    )
    return Match(current, residual, trust, log)


def bandpass(v, q, d, w, width=0.010, denoise=0.0024):
    """Extract normal displacements between two physical scales.

    Compensate for irregular mesh density and ignore unreliable gaps. Apply
    two differences of screened filters so a slow size change stays out.
    """
    if width <= denoise or denoise <= 0:
        raise ValueError("The denoising radius must be smaller than the feature radius")
    L, mass = metric(v, q)
    low = screened(L, mass, width)
    small = screened(L, mass, denoise)
    local = small(d * w) / np.maximum(0.1, small(w))
    coarse = low(d * w) / np.maximum(0.12, low(w))
    r = local - coarse
    return r - low(r * w) / np.maximum(0.15, low(w))


def flow(v, q, offset, confidence, roi, width=0.010, denoise=0.0024, max_mm=2.2):
    if max_mm <= 0:
        raise ValueError("Need a positive amplitude")
    signal = bandpass(v, q, offset, confidence, width, denoise)
    x = signal * 1e3 / max_mm
    # Saturate implausible priors and fade where correspondence is uncertain.
    return max_mm * 0.001 * np.tanh(x) * roi * ramp(0.05, 0.70, confidence)


def contrast(v, q, roi, width=0.009, denoise=0.002, cap=0.002):
    """High frequency shape already on the subject. Suppress smooth scale changes."""
    L, m = metric(v, q)
    small = screened(L, m, denoise)
    low = screened(L, m, width)
    coarse = small(v) - low(v)
    height = dot(coarse - low(coarse), normals(v, q))
    return cap * np.tanh(height / cap) * roi


class LocalMixture:
    """Estimate smoothly varying nonnegative gains with a light prediction test.

    Squared prediction errors are accumulated per sensor. Diffusion acts on
    their sufficient statistics, so unsupported signals shrink to zero. A
    fixed number of projected coordinate minimisation steps handles competing
    guides without an independent dense decomposition at each vertex.
    """

    def __init__(self, v, q, patterns, width=0.028):
        if not patterns:
            raise ValueError("No differential fields")
        self.heights = np.column_stack(patterns)
        if self.heights.shape[0] != len(v) or not np.isfinite(self.heights).all():
            raise ValueError("Invalid source geometry")
        self.diffuse = screened(*metric(v, q), width)
        self.observations = {}

    def add(self, name, operator, target, weight):
        if (
            name in self.observations
            or np.any(weight < 0)
            or not np.isfinite(weight).all()
            or not np.isfinite(target).all()
        ):
            raise ValueError("Invalid or repeated view")
        A = operator @ self.heights
        S = A[:, :, None] * A[:, None, :] * weight[:, None, None]
        rhs = A * (weight * target)[:, None]
        k = S.shape[-1]
        z = self.diffuse(np.column_stack([S.reshape(len(S), k**2), rhs]))
        self.observations[name] = (z[:, : k**2].reshape(-1, k, k), z[:, k**2 :])

    def solve(
        self, exclude=None, noise=0.010, bias=0.24, upper=1.0, steps=10, disabled=()
    ):
        if noise <= 0.0 or upper < 0 or bias < 0 or steps < 1:
            raise ValueError("Invalid regression settings")
        if any(not 0 <= col < self.heights.shape[1] for col in disabled):
            raise ValueError("Check omitted input index")
        use = [item for key, item in self.observations.items() if key != exclude]
        if not use:
            return np.zeros_like(self.heights)
        A = sum(x[0] for x in use)
        b = sum(x[1] for x in use)
        d = np.maximum(A.diagonal(axis1=1, axis2=2), 0)
        denom = d * (1 + bias) + noise**2
        w = np.zeros_like(b)
        for i in range(steps):
            for j in range(len(denom[0])):
                k = j if i % 2 == 0 else len(denom[0]) - j - 1
                if k in disabled:
                    continue
                r = b[:, k] - dot(A[:, k], w) + w[:, k] * d[:, k]
                w[:, k] = np.clip(r / denom[:, k], 0, upper)
        return w

    def offset(self, **params):
        return dot(self.heights, self.solve(**params))
