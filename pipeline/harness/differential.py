"""Rotate rest edges into view-consistent tangent frames, then integrate vector corrections."""

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from base import unit, ramp, normals, triangles
from harness.surface import (
    adjacency,
    surface_spacing,
    linear,
    dot,
    damp_foldovers,
    fuse,
)
from harness.patch import surface_frame
from harness.orbit import rotate


def rotation_edges(edge, ids, x, y):
    # Shortest swing, applied directly to a vector. Input normal flips are rejected upstream.
    source = x[ids]
    target = y[ids]
    w = np.cross(source, target)
    p = np.cross(w, edge)
    return (
        edge + p + np.cross(w, p) / np.maximum(0.05, 1 + dot(source, target))[:, None]
    )


def support(v, length):
    """Thin neighbouring surfaces may have no shared topology, but a common bulk motion."""
    dist, idx = cKDTree(v).query(v, k=18, distance_upper_bound=1.86 * length)
    rows = np.broadcast_to(np.arange(len(v))[:, None], dist.shape)
    ok = (idx != rows) & (idx < len(v))
    w = np.exp(-0.5 * (dist[ok] / length) ** 2)
    M = sparse.csr_matrix((w, (rows[ok], idx[ok])), shape=(len(v), len(v)))
    M = 0.5 * (M + M.T)
    mass = np.asarray(M.sum(1)).ravel()
    return (sparse.diags(mass) - M) / max(1.0, np.median(mass))


def outline(s, v, f, threshold):
    """Surface tangent of each projected source contour expressed in the camera world frame."""
    view = s.view
    c = s.cam
    tri, bc, n, d, w = view.correspond(v + s.delta, f, c, 2100)
    R = rotate(c[None])[0]
    p = (v + s.delta - [0, 0.5 * view.height, 0]) @ R.T
    z = (p[tri] * bc[:, :, None]).sum(1)
    scale = 1.0 / (1.0 - c[6] * z[:, 2])
    J = np.c_[n, dot(z[:, :2], n) * scale * c[6]] @ R
    J *= (scale * c[2])[:, None]
    desired = -J * (d / dot(J, J))[:, None]
    w *= s.quality * s.outline / (1 + (d / threshold) ** 2)
    ix = np.arange(len(tri))
    B = sparse.csr_matrix(
        (bc.ravel(), (ix.repeat(3), tri.ravel())), shape=(len(tri), len(v))
    )
    return B, desired, w


class VectorFit:
    def __init__(self, ref, q, free, skin=None, length=0.0035):
        self.ref, self.q = ref, q
        self.f = triangles(q)
        self.a, self.b, self.D = adjacency(q, len(ref))
        self.area = surface_spacing(self.D, ref)
        self.h = np.sqrt(self.area)
        self.n0 = normals(ref, q)
        self.free = free
        self.skin = skin if skin is not None else free
        self.rest = self.D @ ref
        self.metric = (
            np.clip(
                0.5
                * (self.h[self.a] + self.h[self.b])
                / np.maximum(1.0e-6, np.linalg.norm(self.rest, axis=1)),
                0.4,
                3.8,
            )
            ** 1.25
        )
        self.shift = np.zeros_like(ref)
        self.link = support(ref, length)
        self.L = self.D.T @ sparse.diags(self.metric) @ self.D

    def step(
        self,
        sensors,
        anchors=None,
        prior=None,
        radius=0.026,
        keep=0.088,
        bend=0.020,
        range_gain=0.32,
        data=1.0,
        edge=0.11,
        step=0.74,
        max_displacement=0.013,
        couple=0.095,
    ):
        D = self.D
        ref = self.ref
        v = ref + self.shift
        n = normals(v, self.q)
        samples = [s.scatter(v, n, self.f) for s in sensors]
        g, trust, h, dtrust = fuse(samples, n)
        quality = np.minimum(1, trust) * ramp(0.38, 0.85, dot(n, g)) * self.skin
        # The current rotation transports texture on the tangent plane. The swing below
        # adjusts only the local tangent normal. Preserve spin even on an invisible side.
        frame = surface_frame(ref, v, self.q)
        target = unit(n + (g - n) * (data * quality)[:, None])

        def rotated(i):
            return rotation_edges(
                np.einsum("ni,nij->nj", self.rest, frame[i]), i, n, target
            )

        wanted = 0.5 * (rotated(self.a) + rotated(self.b)) - self.rest
        raw = self.area / radius**2 + 4.0 * (1.0 - self.free) ** 2
        w = range_gain * dtrust * self.skin * self.area / 0.016**2
        pin = raw + w
        rhs = (
            D.T @ (self.metric[:, None] * wanted)
            + (self.shift + n * h[:, None]) * w[:, None]
        )
        if anchors is not None:
            move, weight = anchors
            pin += weight
            rhs += move * weight[:, None]
        if prior is not None:
            move, weight = prior
            pin += weight
            rhs += move * weight[:, None]
        M = (
            (1.0 + keep) * self.L
            + bend * (self.L.T @ self.L)
            + sparse.diags(pin)
            + couple * self.link
        )
        if edge:
            for sensor in sensors:
                A, dist, border = outline(sensor, v, self.f, 0.006)
                B = A.T @ sparse.diags(edge * border)
                M += B @ A
                rhs += B @ (A @ self.shift + dist)
        move = linear(M, rhs)
        length = np.linalg.norm(move, axis=1)
        move *= (
            np.minimum(1, max_displacement / np.maximum(length, 1.0e-10))[:, None]
            * self.free[:, None]
        )
        trial = ref + self.shift + step * (move - self.shift)
        after, alpha = damp_foldovers(ref, trial, self.f, self.D, 0.36)
        self.shift = after - ref
        return dict(
            mm=np.percentile(np.linalg.norm(self.shift, axis=1) * 1000, [50, 90, 100])
            .round(4)
            .tolist(),
            damped=int((alpha < 1).sum()),
            weight=float(np.mean(quality)),
        )
