"""Integrate posed edge frames and camera-space observations on a connected mesh.

All distances in metres. Work across UV boundaries in geometric topology.
Each camera contributes at most one gradient and one metric depth per site.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, cg
from base import unit, ramp, normals, triangles, obj, T
from harness.space import BODY
from harness.orbit import rotate
from raster import sample


def body_quads():
    _, _, q, _, groups = obj(T / "base.obj")
    return q[groups["body"]]


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def stats(x):
    return np.percentile(x, [10, 50, 90]).round(4).tolist()


def adjacency(q, n):
    edges = np.sort(np.stack([q, np.roll(q, -1, axis=1)], axis=-1).reshape(-1, 2), 1)
    a, b = np.unique(edges, axis=0).T
    i = np.arange(len(a))
    d = sparse.csr_matrix(
        (np.tile([-1.0, 1.0], len(a)), (i.repeat(2), np.column_stack([a, b]).ravel())),
        shape=(len(a), n),
    )
    return a, b, d


def unpinch(st):
    """Integrate per-edge rotations to remove the scale loss at a twisted joint."""
    v = st.vertices()[0]
    rest = st.space.geometry(st.mix[0, 2:])[:BODY]
    blend = (st.L @ st.affine[0, :, :, :3].reshape(-1, 9)).reshape(-1, 3, 3)
    u, s, vt = np.linalg.svd(blend)
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
    R = u @ vt
    a, b, d = adjacency(body_quads(), len(v))
    e = np.einsum("nij,nj->ni", 0.5 * (R[a] + R[b]), d @ rest)
    size = np.linalg.norm(d @ rest, axis=1)
    w = 1 / (0.003 + size)
    L = d.T @ sparse.diags(w)
    pin = np.clip((1 - s.min(1)) * 6, 0, 1)
    # Anchor regions moving nearly rigidly. Relax rotational discontinuities.
    mass = (abs(d).T @ w) * (0.012 + 0.077 * (1 - pin))
    m = L @ d + sparse.diags(mass)
    return v + spsolve(m.tocsc(), L @ (e - d @ v))


def visible(view, cam, vertices, n, faces):
    r = rotate(cam[None])[0]
    screen = view.raw(vertices, cam)
    uv, z = screen[:, :2], screen[:, 2]
    depth = view.raster(vertices, faces, cam)[2]
    dz = sample(depth, uv) - z
    # Toward the eye with the same perspective convention as the projection.
    ray = unit(
        np.array([0.0, 0.0, 1.0])
        - cam[6] * ((vertices - [0, view.height / 2, 0]) @ r.T)
    )
    facing = dot(n @ r.T, ray)
    inside = (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < view.size[0] - 1)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < view.size[1] - 1)
    )
    ok = inside * ramp(0.0027, 0.00045, np.abs(dz)) * ramp(0.18, 0.67, facing)
    return r, uv, z, ok


def depth_gauge(raw, z, uv, w):
    """Robust affine depth gauge. Discount a camera when fitted residuals stay large."""
    a = np.column_stack([raw, uv - uv.mean(0), np.ones(len(z))])
    use = w > 0.05
    A = a[use]
    if len(A) < 40:
        return np.zeros_like(z), 0.0, None
    ref = np.array([1.0, 0.0, 0.0, np.median(z[use] - raw[use])])
    reg = np.diag([0.25, 0.84, 0.84, 0.0])
    x = ref.copy()
    for _ in range(4):
        q = w[use] / (1 + ((A @ x - z[use]) / 0.018) ** 2)
        B = A.T * q
        x = np.linalg.solve(B @ A + reg, B @ z[use] + reg @ ref)
    res = a @ x - z
    sigma = max(0.004, 1.4826 * np.median(np.abs(res[use])))
    return res, min(1.0, (0.010 / sigma) ** 2), [float(sigma), *x.tolist()]


@dataclass
class Sensor:
    view: object
    cam: np.ndarray
    fields: dict

    def scatter(self, v, n, f):
        R, uv, z, visible_weight = visible(self.view, self.cam, v, n, f)
        weight = visible_weight * sample(self.fields["valid"].astype("f"), uv)
        target = unit(sample(self.fields["normal"], uv) @ R)
        c = dot(n, target)
        weight *= ramp(0.35, 0.8, c)
        # Restrict depth estimates and normal detail across covered areas.
        covered = sample(self.fields["exclude"].astype("f"), uv)
        weight *= 1.0 - 0.55 * covered
        dz, quality, info = depth_gauge(
            sample(self.fields["depth"], uv), z, self.view.metric(uv), weight
        )
        gap = dz * dot(n, R[2])
        dz_w = weight * quality / (1 + (gap / 0.018) ** 2)
        return target, weight, gap, dz_w, info

    def contours(self, v, n0, f):
        tri, bary, normal, d, w = self.view.correspond(v, f, self.cam, 1800)
        r = rotate(self.cam[None])[0]
        xyz = (v - [0, self.view.height / 2, 0]) @ r.T
        intr = self.cam[6]
        scale = 1.0 / (1.0 - intr * xyz[:, 2])
        delta = n0 @ r.T
        uv = (delta[:, :2] + xyz[:, :2] * (scale * intr * delta[:, 2])[:, None]) * (
            self.cam[2] * scale
        )[:, None]
        s = dot(uv[tri], normal[:, None, :]) * bary
        w *= 1 / (1 + (d / 0.009) ** 2)
        ix = np.arange(len(tri))
        B = sparse.csr_matrix(
            (s.ravel(), (ix.repeat(3), tri.ravel())), shape=(len(tri), len(v))
        )
        return B, -d, w


def fuse(signals, n):
    """Angular consensus rejects opposed evidence without replacing unseen anatomy."""
    vectors, weights, gaps, depth_w, _ = zip(*signals)
    V, W = np.stack(vectors), np.stack(weights)
    target = unit((V * W[:, :, None]).sum(0) + 0.1 * n)
    robust = W / (1 + np.maximum(0, 1 - dot(V, target[None])) / 0.072)
    s = robust.sum(0)
    target = unit((V * robust[:, :, None]).sum(0) + 0.025 * n)
    scale = np.sum(depth_w, 0)
    gap = (np.stack(gaps) * depth_w).sum(0) / np.maximum(scale, 1.0e-7)
    return target, np.minimum(s, 1.4), gap, np.minimum(scale, 1.5)


def surface_spacing(d, v):
    # Local approximation to area per vertex in metres squared.
    degree = np.asarray(abs(d).sum(0)).ravel()
    e = d @ v
    return np.maximum((abs(d).T @ dot(e, e)) / np.maximum(1, degree), 1.0e-10)


def oriented_area(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def ratio(before, after, f):
    ref = oriented_area(before, f)
    new = oriented_area(after, f)
    return dot(ref, new) / np.maximum(1.0e-24, dot(ref, ref))


def damp_foldovers(ref, proposal, f, D, threshold=0.28):
    """Backtrack neighbourhoods with excessive oriented area loss, including thin folds."""
    diff = proposal - ref
    A = abs(D).T @ abs(D)
    mass = np.asarray(A.sum(1)).reshape(-1)
    w = np.ones(len(ref))
    for _ in range(24):
        v = ref + w[:, None] * diff
        r = ratio(ref, v, f)
        bad = r < threshold
        if not bad.any():
            return v, w
        pins = np.unique(f[bad])
        accept = np.ones(len(w))
        accept[pins] = 0.56
        for step in range(3):
            accept = np.minimum(accept, A @ accept / np.maximum(mass, 1))
        w *= accept
    raise ValueError(f"Unresolved deformation at {bad.sum()} triangles")


def linear(M, b):
    if len(b) <= 60000:
        return spsolve(M.tocsc(), b)
    if b.ndim == 2:
        return np.column_stack([linear(M, d) for d in b.T])
    P = sparse.diags(1.0 / np.maximum(1.0e-10, M.diagonal()))
    x, info = cg(M.tocsr(), b, M=P, rtol=3.0e-5, maxiter=450)
    if info != 0:
        raise ValueError(f"Solve failed {info}")
    return x


def carrier(ref, q, area, D, scale):
    """Parallel displacements on tight creases, smooth over short geometric distances."""
    original = normals(ref, q)
    if not scale:
        return original
    mass = area / scale**2
    filtered = unit(linear(sparse.diags(mass) + D.T @ D, mass[:, None] * original))
    return unit(0.05 * original + 0.95 * filtered)


class Integrator:
    def __init__(self, ref, q, freedom=None, scale=0.010):
        self.ref, self.q = ref, q
        self.f = triangles(q)
        self.a, self.b, self.D = adjacency(q, len(ref))
        self.area = surface_spacing(self.D, ref)
        self.n0 = carrier(ref, q, self.area, self.D, scale)
        self.h = np.sqrt(self.area)
        self.free = np.ones(len(ref)) if freedom is None else np.asarray(freedom)
        self.current = np.zeros(len(ref))
        self.length = np.linalg.norm(self.D @ ref, axis=1)
        self.metric = (
            np.clip(
                (0.5 * (self.h[self.a] + self.h[self.b]))
                / np.maximum(0.0001, self.length),
                0.40,
                3.8,
            )
            ** 1.25
        )

    def geometry(self):
        return self.ref + self.n0 * self.current[:, None]

    def step(
        self,
        signals,
        contours,
        radius=0.035,
        stiff=0.24,
        photo=1.0,
        range_gain=0.25,
        edge_gain=0.07,
        retention=0.15,
        prior=None,
        rate=0.65,
        limit=0.018,
    ):
        v = self.geometry()
        n = normals(v, self.q)
        a, b, D = self.a, self.b, self.D
        g, trust, h, dtrust = fuse(signals, n)
        # Add the measured change of tangent, preserving mean local curvature.
        # The unknown is a scalar displacement on the frozen rest normals.
        delta = g - n
        slope = -dot((delta[a] + delta[b]) * 0.5, D @ v)
        confidence = np.sqrt(trust[a] * trust[b]) * ramp(0.22, 0.91, dot(n[a], n[b]))
        edge = photo * confidence * self.metric
        keep = (retention + 0.18 * (1 - np.minimum(confidence, 1))) * self.metric
        # The absolute prior limits drift of the depth gauge in unconstrained regions.
        pin = self.area / (radius**2) + 25 * (1.0 - self.free) ** 2
        w_depth = dtrust * range_gain * self.area / (0.029**2)
        goal = h + self.current
        bvec = D.T @ (edge * (slope + D @ self.current)) + w_depth * goal
        if prior is not None:
            hint, weight = prior
            pin = pin + weight
            bvec = bvec + weight * hint
        L = D.T @ sparse.diags(self.metric) @ D
        reg = stiff * np.clip(0.008 / self.h, 0.35, 1.6)
        M = (
            D.T @ sparse.diags(edge + keep) @ D
            + L @ sparse.diags(reg * 0.10) @ L
            + sparse.diags(pin + w_depth + 1.0e-6)
        )
        for B, dd, w in contours:
            left = B.T @ sparse.diags(edge_gain * w)
            M += left @ B
            bvec += left @ (dd + B @ self.current)
        movable = self.free > 0.02
        wanted = np.zeros_like(bvec)
        wanted[movable] = linear(M.tocsr()[movable, :][:, movable], bvec[movable])
        # Prevent local scale loss. Pins are continuous to avoid a band at the neck.
        proposed = np.clip(wanted, -limit, limit) * self.free
        trial = self.current + rate * (proposed - self.current)
        _, alpha = damp_foldovers(
            self.ref, self.ref + self.n0 * trial[:, None], self.f, self.D
        )
        self.current = trial * alpha
        if not np.isfinite(self.current).all():
            raise ValueError("Unstable normal integration")
        return {
            "damped": int((alpha < 1).sum()),
            "support": round(float((trust > 0.1).mean()), 4),
            "displacement_mm": stats(self.current * 1000),
        }
