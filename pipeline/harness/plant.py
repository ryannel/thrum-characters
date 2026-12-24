"""Anatomical coordinates and a constrained fit for closed, planted feet.

Geometry and its linear modes are in metres. Segment each digit on the graph of
the original skin using the same joint helpers as the rest of the harness.
"""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from base import T, obj, ramp, unit, normals, triangles
from harness.surface import adjacency, surface_spacing, linear, dot, visible
from harness.orbit import rotate
from raster import sample


@lru_cache(maxsize=1)
def landmarks():
    _, _, q, _, tags = obj(T / "base.obj")
    return {k: np.unique(q[v]) for k, v in tags.items() if "-toe-" in k}


@dataclass
class Sole:
    name: str
    axes: np.ndarray
    foot: np.ndarray
    joints: list
    scale: float

    @classmethod
    def from_pose(cls, state, side):
        if side not in ("Left", "Right"):
            raise ValueError("Check foot side")
        r, t = state.matrices()[side + "Foot"]
        world = state.space.geometry(state.mix[0, 2:]) @ r.T + t
        axes = r @ np.diag([1 if side == "Left" else -1, 1, 1])
        foot = state.single()[1][side + "Foot"][0].copy()
        foot[1] = t[1]
        local = (world - foot) @ axes
        tags = landmarks()
        rows = []
        for i in range(1, 6):
            tag = f"joint-{side[0].lower()}-toe-{i}-"
            rows.append(
                np.array(
                    [local[tags[tag + str(j)]].mean(0) for j in range(1, 4 + (i > 1))]
                )
            )
        scale = rows[0][-1, 2] / 0.214
        if not 0.58 < scale < 1.6:
            raise ValueError("Check toe helper frame")
        return cls(side, axes, foot, rows, scale)

    def coordinates(self, v):
        # Millimetres at nominal foot size.
        return (v - self.foot) @ self.axes * (1.0e3 / self.scale)

    def marks(self):
        return [r * (1.0e3 / self.scale) for r in self.joints]


def segments(points, quads, markers):
    """Find a transverse cut exposing all five disjoint digits, then diffuse proximally."""
    x, y, z = points.T
    start = np.array([row[0] for row in markers])
    end = np.array([row[-1] for row in markers])
    if len(start) != 5 or np.any(np.diff(start[:, 0]) <= 0):
        raise ValueError("Check medial to lateral order")
    depth = z - np.interp(x, start[:, 0], start[:, 2])
    a, b, D = adjacency(quads, len(points))
    G = abs(D).T @ abs(D)
    label = np.full(len(points), -1)
    for cut in np.arange(6.0, 24.1, 0.5):
        ids = np.flatnonzero(depth >= cut)
        count, n = connected_components(G[ids][:, ids])
        if count != 5 or np.min(np.bincount(n)) < 15:
            continue
        which = np.array([points[ids[n == i], 0].mean() for i in range(5)]).argsort()
        labels = which.argsort()[n]
        if (
            np.max(
                [
                    np.min(np.linalg.norm(points[ids[labels == i]] - p, axis=1))
                    for i, p in enumerate(end)
                ]
            )
            > 10.0
        ):
            continue
        label[ids] = labels
        break
    if np.min(np.bincount(label + 1), initial=1000) < 1 or label.max() != 4:
        raise ValueError("Could not separate five digits in the cage")
    # Keep toe ends rigidly classified. Transition smoothly where the skin is shared.
    h = surface_spacing(D, points)
    edges = np.linalg.norm(D @ points, axis=1)
    length = np.sqrt(h[a]) + np.sqrt(h[b])
    L = D.T @ sparse.diags(np.clip(length / np.maximum(2 * edges, 0.01), 0.2, 3.0)) @ D
    free = (label < 0) & (depth > -26.0)
    fixed = np.eye(6)[label + 1, 1:]
    W = (L + sparse.diags(h / 17.0**2)).tocsr()
    fixed[free] = linear(W[free][:, free], -(W @ fixed)[free])
    norm = np.maximum(fixed.sum(1, keepdims=True), 0.27)
    weights = fixed / norm * ramp(-20.0, cut + 2.0, depth)[:, None]
    return depth, label, weights


def modes(frame, v, q):
    """Fixed bilateral parameters shared in the two anatomical foot frames."""
    local = frame.coordinates(v)
    x, y, z = local.T
    markers = frame.marks()
    depth, labels, weights = segments(local, q, markers)
    zero = np.zeros(len(v))
    upper = ramp(209.0, 88.0, y)
    width = ramp(-58.0, 137.0, z)
    fore = ramp(11.0, 155.0, z)
    below = ramp(86.0, 9.0, y)
    heel = ramp(54.0, -2.0, z) * ramp(93.0, 29.0, y)
    arch = np.exp(-0.5 * ((z - 62.0) / 36.0) ** 2)
    inner = ramp(22.0, -18.0, x)
    tip = weights.sum(1)
    ball = ramp(47.0, 138.0, z) * ramp(26.0, -8.0, depth)
    ankle = np.exp(-0.5 * ((y - 73.0) / 31.0) ** 2)
    options = {}

    def add(name, a=zero, b=zero, c=zero):
        move = np.column_stack([a, b, c]) * upper[:, None]
        options[name] = (move @ frame.axes.T) * (frame.scale * 0.001)

    add("turn", 0.048 * z, zero, -0.048 * x)
    add("length", zero, zero, 0.04 * z)
    add("heel width", 0.108 * x * heel)
    add("heel depth", zero, zero, heel * 4.0)
    add("ankle", 0.078 * x * ankle, zero, 0.076 * z * ankle * ramp(64.0, 20.0, z))
    add("forefoot", 0.068 * (x - 6.0) * width)
    add("ball volume", zero, 4.2 * ball * ramp(3.0, 35.0, y))
    add("instep", zero, arch * 5.7 * ramp(15.0, 49.0, y))
    add("medial arch", zero, 4.4 * arch * below * inner)
    add("arch", zero, arch * below * 2.7)
    add("heel pad", zero, -2.8 * heel * below)
    add("ball pad", zero, -3.3 * ball * ramp(36.0, 4.0, y))
    add("instep width", 0.085 * x * arch)
    add("adduction", -tip * (x - 7.0) * 0.076)
    add("toe axis", 3.7 * fore)
    for i, (locus, w) in enumerate(zip(markers, weights.T)):
        rel = z - locus[0, 2]
        spine = np.interp(z, locus[:, 2], locus[:, 0])
        rise = np.interp(z, locus[:, 2], locus[:, 1])
        length = locus[-1, 2] - locus[0, 2]
        along = ramp(-3.0, 0.83 * length, rel) * w
        pad = ramp(0.17, 0.57, rel / length) * w
        add(f"{i + 1} length", zero, zero, 3.45 * along)
        add(f"{i + 1} offset", 1.77 * w)
        add(f"{i + 1} turn", 1.67 * along)
        add(f"{i + 1} height", zero, 3.2 * w)
        add(f"{i + 1} pitch", zero, 2.1 * along)
        add(f"{i + 1} pad", 0.13 * (x - spine) * pad, 0.12 * (y - rise) * pad)
        add(f"{i + 1} sole", zero, -1.85 * w * ramp(2.0, -7.0, y - rise))
    channels = np.column_stack([weights, heel, ball, upper])
    return np.stack(list(options.values()), axis=2), tuple(options), channels


def nearest_gaps(v, fields, threshold=0.55):
    """One nearest-neighbour test in each direction for every adjacent pair."""
    contacts = {}
    for i in range(4):
        pairs = []
        a, b = [np.flatnonzero(fields[:, k] > threshold) for k in (i, i + 1)]
        if not len(a) or not len(b):
            raise ValueError("Missing toe samples")
        for _ in range(2):
            d, j = cKDTree(v[b]).query(v[a])
            pairs.append(np.column_stack([a, b[j]]))
            a, b = b, a
        ids = np.vstack(pairs)
        length = np.linalg.norm(v[ids[:, 0]] - v[ids[:, 1]], axis=1)
        contacts[str(i + 1)] = ids, length
    return contacts


def derivative(v, cam, height, direction):
    """Derivative of a projected physical contour residual at a point in space."""
    r = rotate(cam[None])[0]
    xyz = (v - [0, height / 2, 0]) @ r.T
    k = 1.0 / (1.0 - cam[6] * xyz[:, 2])
    row = direction @ r[:2] + (dot(xyz[:, :2], direction) * cam[6] * k)[:, None] * r[2]
    return row * (cam[2] * k[:, None])


class Equations:
    def __init__(self, n):
        self.A = np.eye(n)
        self.b = np.zeros(n)
        self.cost = {}

    def add(self, key, J, d, w, sigma):
        if not len(d):
            return
        J = J / sigma
        rhs = d / sigma
        scale = np.broadcast_to(w, len(d))
        if not np.isfinite(rhs).all() or not np.isfinite(J).all() or np.any(scale < 0):
            raise ValueError("Invalid constraints")
        W = J.T * scale
        self.A += W @ J
        self.b += W @ rhs
        self.cost[key] = (
            round(float(np.sqrt(np.average(d * d, weights=scale))) * 1.0e3, 4)
            if scale.sum() > 0
            else 0.0
        )

    def step(self, x, damping=0.003):
        A = self.A + damping * np.diag(np.diag(self.A))
        return np.linalg.solve(A, self.b - x)


def edge_rows(sensor, v, f, motion, free):
    loc = sensor.view
    ix, bc, n, d, w = loc.correspond(v, f, sensor.cam, 1800)
    active = (w > 0.015) & ((bc * free[ix]).sum(1) > 0.05)
    ix, bc, n, d, w = [t[active] for t in (ix, bc, n, d, w)]
    p = np.einsum("ni,nij->nj", bc, v[ix])
    row = derivative(p, sensor.cam, loc.height, n)
    J = np.einsum("ni,nj,nijk->nk", bc, row, motion[ix], optimize=True)
    wt = w * (bc * free[ix]).sum(1) / (1 + (d / 0.006) ** 2)
    return J, -d, wt


def slope_rows(sensor, v, q, motion, free):
    n = normals(v, q)
    r, uv, _, vis = visible(sensor.view, sensor.cam, v, n, triangles(q))
    valid = sample(sensor.fields["valid"].astype("f"), uv)
    target = unit(sample(sensor.fields["normal"], uv) @ r)
    a, b, _ = adjacency(q, len(v))
    k = unit(target[a] + target[b])
    edge = v[b] - v[a]
    length = np.maximum(0.0001, np.linalg.norm(edge, axis=1))
    d = dot(k, edge)
    match = free * vis * valid * ramp(0.68, 0.94, dot(n, target))
    keep = np.minimum(match[a], match[b]) / (1 + (d / length / 0.24) ** 2)
    ids = np.flatnonzero(keep > 0.03)
    if len(ids) > 2200:
        ids = ids[np.linspace(0, len(ids) - 1, 2200, dtype=int)]
    a, b = a[ids], b[ids]
    row = np.einsum("ni,nij->nj", k[ids], motion[b] - motion[a])
    scale = 0.0035 / length[ids]
    return row * scale[:, None], -d[ids] * scale, keep[ids]


def supports(v, channels):
    """Signed clearances of the toe pads, heel and ball to a common ground plane."""
    pads = []
    for i, channel in enumerate(channels[:, :7].T):
        ids = np.flatnonzero(channel > 0.58)
        if not len(ids):
            raise ValueError("Missing support region")
        pads.append(ids)
    return pads


def ground(eqs, v, motion, channels, ground, strength):
    if strength <= 0:
        return
    y = v[:, 1] - ground
    low = y < 0.0
    if low.any():
        eqs.add(
            "floor",
            motion[low, 1],
            -y[low],
            strength * 18.0 / max(4, low.sum()),
            0.00028,
        )
    # Anchor each first contact, distributing the load over a small patch.
    for i, ids in enumerate(supports(v, channels)):
        minimum = y[ids].min()
        distances = y[ids] - minimum
        wt = np.exp(-distances / (0.00052 if i < 5 else 0.0012))
        keep = wt > 0.015
        target = np.minimum(0.64 * distances, 0.002)
        eqs.add(
            f"support {i}",
            motion[ids[keep], 1],
            (target - y[ids])[keep],
            strength * wt[keep] / wt.sum(),
            0.00052 if i < 5 else 0.00044,
        )


def clearances(eqs, v, motion, fields, strength, desired=0.00072):
    if strength <= 0:
        return
    for key, (pairs, d) in nearest_gaps(v, fields, 0.56).items():
        a, b = pairs.T
        important = d < (desired + 0.00073)
        nearest = d < d.min() + 0.00125
        active = important | nearest
        i, j = a[active], b[active]
        step = unit(v[i] - v[j])
        J = np.einsum("ni,nij->nj", step, motion[i] - motion[j])
        delta = desired - d[active]
        wt = np.where(delta > 0, 15.0, 1.0) / max(2, active.sum())
        eqs.add("gap " + key, J, delta, strength * wt, 0.00046)


def smooth_modes(v, q, motion, radius):
    """Stop a thin skin triangle between two digits from transferring a discontinuity."""
    from harness.elastic import all_halves, jacobian

    if radius < 0:
        raise ValueError("Check smoothing radius")
    if radius == 0:
        return motion
    J, area = jacobian(v, all_halves(q))
    D = adjacency(q, len(v))[-1]
    h = surface_spacing(D, v)
    scale = np.sqrt(np.median(h))
    strain = 0.5 * J.T @ sparse.diags(np.maximum(0.12 * scale**2, area).repeat(2)) @ J
    pin = h / radius**2
    Q = strain + sparse.diags(pin)
    field = linear(Q.tocsr(), motion.reshape(len(v), -1) * pin[:, None])
    return field.reshape(motion.shape) * ramp(0.266, 0.222, v[:, 1, None, None])
