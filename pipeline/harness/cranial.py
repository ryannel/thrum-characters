"""Anatomical landmarks and local pose registration for the connected head.

Head, neck, eyelids and mouth use the same HM08 indices as the body.
Distances are metres except inside the site interpolator and diagnostics.
"""

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from harness.patch import around
from harness.orbit import rotate
from base import ramp, triangles, normals
from conform import mirror, LID
from orbital import RINGS as EYE
from lip_rings import BOOTH as LIPS
from raster import sample

# Corresponding source points run from the middle towards the same corner.
LIP = (
    (
        [0, 37, 39, 40, 185, 61],
        [17, 84, 181, 91, 146, 61],
        [13, 82, 81, 80, 191, 78],
        [14, 87, 178, 88, 95, 78],
    ),
    (
        [0, 267, 269, 270, 409, 291],
        [17, 314, 405, 321, 375, 291],
        [13, 312, 311, 310, 415, 308],
        [14, 317, 402, 318, 324, 308],
    ),
)


def landmarks():
    tags = [
        (133, 168, 2.0),
        (135, 6, 2.0),
        (294, 4, 1.4),
        (317, 2, 2.0),
        (455, 0, 1.7),
        (496, 17, 1.9),
        (747, 152, 3.0),
    ]
    for axis in (0, 1):
        ids = np.arange(len(mirror())) if axis else mirror()
        upper, lower, _ = EYE[axis]
        for j, k, sigma in [
            (7, upper[-1], 1.9),
            (21, upper[0], 1.6),
            (0, upper[4], 2.1),
            (15, lower[4], 2.1),
        ]:
            tags.append((int(ids[LID[j]]), k, sigma))
        for vertex, r, l, sigma in [
            (7086, 98, 327, 1.9),
            (7191, 61, 291, 2.0),
            (11904, 172, 397, 6.8),
            (11901, 149, 378, 7.2),
            (7449, 148, 377, 5.6),
            (11800, 127, 356, 6.4),
            (11788, 93, 323, 6.0),
        ]:
            tags.append((int(ids[vertex]), l if axis else r, sigma))
    return np.array(tags)


def projection_delta(ob, cam, v, goal):
    R = rotate(cam[None])[0]
    z = (v - [0, ob.height / 2, 0]) @ R[2]
    off = ob.metric(goal) - ob.metric(ob.raw(v, cam)[:, :2])
    return off * ((1.0 - z * cam[6]) / cam[2])[:, None] @ R[:2]


class Morph:
    """A smooth displacement can be carried to internal parts as well as skin."""

    def __init__(self, src, move, weights, eye):
        self.src, self.move, self.weights, self.eye = src, move, weights, eye
        self.model = RBFInterpolator(src * 1000, move, smoothing=weights)

    def __call__(self, p):
        amount = ramp(self.eye - 0.184, self.eye - 0.111, p[:, 1])
        out = np.zeros_like(p)
        use = amount > 0
        out[use] = self.model(p[use] * 1000) * amount[use, None]
        return out

    def save(self):
        return dict(src=self.src, move=self.move, weights=self.weights, eye=self.eye)


def wrap(v, s, marks):
    ob, c = s.view, s.cam
    uv = ob.raw(v, c)[:, :2]
    ix = []
    goal = []
    jitter = []

    def anchor(i, xy, sig):
        ix.append(i)
        goal.append(xy)
        jitter.append(float(sig) ** 2)

    for vertex, mp, sd in landmarks():
        vertex = int(vertex)
        if vertex in {455, 496} or vertex in LID or vertex in mirror()[LID]:
            continue
        sigma = 1.8 * sd
        scale = 1.0
        if sd > 4:
            scale = 0.62
        anchor(vertex, uv[vertex] + (marks[int(mp), :2] - uv[vertex]) * scale, sigma)
    for axis in (0, 1):
        ring = LID if axis else mirror()[LID]
        source = uv[ring]
        upper, lower, _ = EYE[axis]
        signed = 1 if axis else -1
        for direction, chain in [
            (upper, [21, 24, 26, 0, 2, 4, 7]),
            (lower, [19, 17, 15, 13, 11, 9]),
        ]:
            curve = marks[direction, :2]
            for i in chain:
                u = np.clip(
                    (source[i, 0] - source[21, 0]) / (source[7, 0] - source[21, 0]),
                    0,
                    1,
                )
                x = curve[0, 0] * (1 - u) + curve[-1, 0] * u
                y = np.interp(signed * x, signed * curve[:, 0], curve[:, 1])
                anchor(ring[i], [x, y], 2.3)
        loops = LIPS[axis]
        high, low, top, bottom = LIP[axis]
        span = uv[loops[2, 12], 0] - uv[loops[2, 0], 0]
        for row, indices, arc, lip in [
            (2, [0, 3, 6, 8, 10], top, 1),
            (2, [19, 17, 16, 14], bottom, -1),
            (7, [0, 3, 6, 8, 10], high, 1),
            (6, [19, 17, 16, 14], low, -1),
        ]:
            pts = marks[arc, :2]
            for i in indices:
                if i in (0, 19) and not axis:
                    continue
                k = loops[row, i]
                frac = (uv[k, 0] - uv[loops[2, 0], 0]) / (
                    span * (1.12 if row != 2 else 1)
                )
                x = pts[0, 0] + (pts[-1, 0] - pts[0, 0]) * np.clip(frac, 0, 1)
                y = np.interp(signed * x, signed * pts[:, 0], pts[:, 1])
                if row == 2:
                    # Shift both rolls by the seam centre. Close across the thickness later.
                    y -= lip * 1.15
                anchor(k, [x, y], 2.9 if row == 2 else 4.3)
    eye = 0.5 * (v[LID[0], 1] + v[LID[15], 1])
    sites = v[ix]
    change = projection_delta(ob, c, sites, np.array(goal))
    # Place no-motion constraints around the calvarium, ear roots and base of the neck.
    from scipy.spatial import cKDTree

    samples = v[
        (v[:, 1] > eye - 0.18)
        & (
            (v[:, 2] < v[294, 2] - 0.1)
            | (v[:, 1] > eye + 0.070)
            | (v[:, 1] < eye - 0.125)
        )
    ]
    _, k = np.unique(np.round(samples / 0.031), axis=0, return_index=True)
    fixed = samples[k]
    use = cKDTree(sites).query(fixed)[0] > 0.026
    fixed = fixed[use]
    return Morph(
        np.vstack([sites, fixed]),
        np.vstack([change, np.zeros_like(fixed)]),
        np.r_[jitter, np.full(len(fixed), 130.0)],
        eye,
    )


@dataclass
class Framing:
    sensor: object
    marks: np.ndarray
    pivot: np.ndarray
    delta: np.ndarray

    @property
    def camera(self):
        return around(self.sensor.cam, self.pivot, self.delta, self.sensor.view.height)

    def fitted(self):
        from harness.surface import Sensor

        c, shift = self.camera
        return Sensor(self.sensor.view, c, self.sensor.fields), shift

    def raw(self, v):
        c, shift = self.camera
        return self.sensor.view.raw(v + shift, c)


def refine_camera(framing, v, q, free, steps=6, normal=True):
    """Adjust the crop camera around the head. Keep estimated perspective and design height."""
    ob = framing.sensor.view
    c = framing.sensor.cam
    h = ob.height
    R0 = rotate(c[None])[0]
    anchor = (framing.pivot - [0, h / 2, 0]) @ R0.T
    pivot = anchor[:2] * c[2] / (1.0 - c[6] * anchor[2])
    f = triangles(q)
    N = normals(v, q)

    def project_local(a, p):
        r = Rotation.from_rotvec(a[2:5]).as_matrix() @ R0
        vec = (p - framing.pivot) @ r.T + anchor
        xy = vec[:, :2] * (c[2] / (1.0 - c[6] * vec[:, 2:3]))
        return pivot + (xy - pivot) * np.exp(a[5]) + a[:2] + c[:2]

    tags = landmarks()
    idx = tags[:, 0].astype(int)
    weights = tags[:, 2] * 0.001
    side = np.sign(R0[2, 0])
    profile = abs(R0[2, 0])
    if len(framing.marks):
        goal = ob.metric(framing.marks[tags[:, 1].astype(int), :2])
        far = (np.sign(v[idx, 0]) * side < 0) & (abs(v[idx, 0]) > 0.01)
        weights = weights * (1.0 + far * profile**2 * 9.0 + profile**5 * 0.65)
    spread = np.array([0.016, 0.016, 0.083, 0.086, 0.051, 0.030])
    if ob.name == "front":
        spread *= np.array([0.08, 0.12, 0.17, 0.19, 0.3, 0.22])
    a = framing.delta.copy()
    trace = []
    from harness.surface import visible

    for i in range(steps):
        cam, disp = around(c, framing.pivot, a, h)
        t, b, n, error, w = ob.correspond(v + disp, f, cam, 1800)
        points = (v[t] * b[:, :, None]).sum(1)
        weight = w * (free[t] * b).sum(1)
        weight *= 1.0 / (1.0 + (error / (0.009 if i < 2 else 0.0045)) ** 2)
        wt = np.sqrt(weight * 45 / np.maximum(weight.sum(), 1)) / 0.0025
        before = project_local(a, points)
        have_normal = normal and i >= 2
        if have_normal:
            R, uv, z, seen = visible(ob, cam, v + disp, N, f)
            valid = sample(framing.sensor.fields["valid"].astype("f"), uv)
            ids = np.flatnonzero((valid * seen * free) > 0.56)[::2]
            base = sample(framing.sensor.fields["normal"], uv[ids])
            step = np.eye(2) * 2.5
            field = framing.sensor.fields["normal"]
            grad = np.stack(
                [
                    (sample(field, uv[ids] + r) - sample(field, uv[ids] - r)) / 5.0
                    for r in step
                ],
                1,
            )
            ref = project_local(a, v[ids])
            diff = (N[ids] @ R.T) - base
            nat = np.sqrt(110.0 / max(1, len(ids))) / 0.185
            nw = nat / np.sqrt(1 + np.sum(diff**2, axis=1) / 0.32**2)

        def residual(x):
            out = [
                x / spread,
                (((project_local(x, points) - before) * n).sum(1) + error) * wt,
            ]
            if len(framing.marks):
                dx = (project_local(x, v[idx]) - goal) / weights[:, None]
                out.append((dx / np.sqrt(1 + (dx / 2.1) ** 2)).ravel())
            if have_normal:
                world = N[ids] @ R0.T @ Rotation.from_rotvec(x[2:5]).as_matrix().T
                shift = (project_local(x, v[ids]) - ref) / [ob.pitch, -ob.pitch]
                expected = base + np.einsum("ni,nij->nj", shift, grad)
                out.append(((world - expected) * nw[:, None]).ravel())
            return np.concatenate(out)

        now = least_squares(residual, a, max_nfev=12, method="lm")
        a = now.x
        trace.append(round(float(np.median(abs(error[weight > 0.4])) * 1.0e3), 2))
    framing.delta = a
    return trace
