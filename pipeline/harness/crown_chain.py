"""Shape an arch by turning whole crowns around their shared contact regions.

The placement lives in the bind pose, in mm. Each side starts on the same
central pivot. The gum follows neighbouring crown transforms. Rotation is
about the head's up axis, with mirrored angular increments on the two sides.
"""

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from harness.visible_arch import ArchFrame


def contact(a, b):
    # Average the closest samples in both directions. Limit the influence
    # of a high-density patch or an accidental single tip.
    if min(len(a), len(b)) < 3:
        raise ValueError("Check neighbour geometry")

    def near(p, q):
        d, j = cKDTree(p).query(q)
        i = np.argsort(d, kind="stable")[: max(5, int(0.05 * len(q)))]
        return np.mean(0.5 * (p[j[i]] + q[i]), axis=0)

    return (near(a, b) + near(b, a)) * 0.5


def local_weights(points, parts, radius):
    if not 0.25 <= radius <= 50:
        raise ValueError("Check blend radius")
    dist = np.column_stack([cKDTree(p).query(points)[0] for p in parts])
    log = -0.5 * np.square(dist / radius)
    a = np.exp(log - log.max(1, keepdims=True))
    return a / a.sum(1, keepdims=True)


def coefficients(x, weights):
    if (
        weights.shape[0] != len(x)
        or x.shape[1:] != (3,)
        or not np.isfinite(x).all()
        or not np.isfinite(weights).all()
        or np.any(weights < 0.0)
        or not np.allclose(weights.sum(1), 1.0)
    ):
        raise ValueError("Check binding")
    return (np.c_[x, np.ones(len(x))][:, None, :] * weights[:, :, None]).reshape(
        (len(x), -1)
    )


def split(a, b):
    # Maximize the gap between extreme projections on a unit vector.
    from scipy.optimize import minimize

    p = a.mean(0)
    x = a - p
    y = b - p
    n = y.mean(0)
    n /= np.linalg.norm(n)
    M = np.vstack(
        [
            np.column_stack([-x, np.ones(len(x)), np.zeros(len(x))]),
            np.column_stack([y, -np.ones(len(y)), -np.ones(len(y))]),
        ]
    )
    obj = np.array([0.0, 0.0, 0.0, 0.0, -1.0])
    r = minimize(
        lambda q: float(q @ obj),
        np.r_[n, max(x @ n), min(y @ n) - max(x @ n)],
        jac=lambda q: obj,
        constraints=[
            dict(type="ineq", fun=lambda q: M @ q, jac=lambda q: M),
            dict(
                type="ineq",
                fun=lambda q: 1.0 - q[:3] @ q[:3],
                jac=lambda q: np.r_[-2.0 * q[:3], 0.0, 0.0],
            ),
        ],
        method="SLSQP",
        options=dict(ftol=1.0e-10, maxiter=80),
    )
    n = r.x[:3]
    if np.linalg.norm(n) < 0.9:
        return n, -1.0
    n = n / np.linalg.norm(n)
    return n, min(y @ n) - max(x @ n)


class Spacing:
    """Transport separating planes, closing each joint from the middle out."""

    def __init__(self, layout):
        x = layout.pieces
        self.left = a = np.r_[0, np.arange(6), np.arange(7, 13)]
        self.right = b = np.r_[7, np.arange(1, 7), np.arange(8, 14)]
        rows = [split(x[i], x[j]) for i, j in zip(a, b, strict=True)]
        self.n = np.array([r[0] for r in rows])
        self.gap = np.array([r[1] for r in rows])
        if np.any(self.gap < 0.0001):
            raise ValueError("Interleaved or nonseparable crowns")
        self.cloud = []
        for idx in (a, b):
            blocks = [x[j] for j in idx]
            lengths = [len(u) for u in blocks]
            self.cloud.append(
                (
                    np.vstack(blocks),
                    np.repeat(np.arange(len(a)), lengths),
                    np.r_[0, np.cumsum(lengths)[:-1]],
                )
            )

    def apply(self, A, d):
        a, b = self.left, self.right
        inv = np.linalg.inv(A)
        # Column transforms map points. Their inverse transpose carries a
        # plane. Both supporting surfaces contribute to its new direction.
        n = np.einsum("ni,nij->nj", self.n, inv[a] + inv[b])
        mag = np.linalg.norm(n, axis=1)
        if mag.min() < 0.01:
            raise ValueError("Degenerate plane")
        n /= mag[:, None]
        gap = np.einsum("ni,ni->n", d[b] - d[a], n)
        for i, j in enumerate((a, b)):
            points, order, index = self.cloud[i]
            w = np.einsum("ni,nij->nj", n, A[j])
            values = np.einsum("ni,ni->n", points, w[order])
            gap += (
                np.minimum.reduceat(values, index)
                if i
                else -np.maximum.reduceat(values, index)
            )
        # Preserve the measured projected separation between neighbours.
        # Apply the central correction symmetrically before marching back.
        delta = n * (self.gap - gap)[:, None]
        offset = np.zeros_like(d).reshape(2, 7, 3)
        offset[0] -= 0.5 * delta[0]
        offset[1] += 0.5 * delta[0]
        offset[:, 1:] += np.cumsum(delta[1:].reshape(2, 6, 3), axis=1)
        return d + offset.reshape(d.shape)


@dataclass
class Layout:
    origin: np.ndarray
    joints: np.ndarray
    pieces: list
    binding: np.ndarray
    slots: np.ndarray
    owners: np.ndarray

    @classmethod
    def from_mesh(cls, v, t, labels, radius=3.0):
        m = ArchFrame(v, t, labels)
        slots = np.r_[-np.arange(1, 8), np.arange(1, 8)]
        if set(labels) - {0} != set(slots):
            raise ValueError("Expected seven numbered crowns on either side")
        groups = [np.unique(t[labels == j]) for j in slots]
        vertex = np.concatenate(groups + [np.unique(t[labels == 0])])
        if len(vertex) != len(v) or len(np.unique(vertex)) != len(v):
            raise ValueError("Check disconnected crown and gum components")
        points = [v[q] - m.center for q in groups]
        mid = contact(points[0], points[7])
        joints = []
        for side in range(2):
            teeth = points[side * 7 : side * 7 + 7]
            joints.append([mid] + [contact(a, b) for a, b in zip(teeth, teeth[1:])])
        weights = np.zeros((len(v), len(slots)))
        for j, q in enumerate(groups):
            weights[q, j] = 1.0
        gum = np.unique(t[labels == 0])
        if len(gum):
            weights[gum] = local_weights(v[gum] - m.center, points, radius)
        owners = (weights @ slots).astype(int)
        owners[gum] = 0
        return cls(
            m.center,
            np.concatenate(joints, axis=0),
            points,
            coefficients(v - m.center, weights),
            slots,
            owners,
        )

    def smooth(self, v, radius=4.0):
        x = v - self.origin
        return coefficients(x, local_weights(x, self.pieces, radius))


class Chain:
    def __init__(
        self, v, t, labels, *, mode="scale", cap=0.14, layout=None, spacing=True
    ):
        if mode not in ("turn", "scale", "lift") or not 0 < cap <= 0.4:
            raise ValueError("Check treatment")
        self.v = v
        self.mode = mode
        self.cap = cap
        self.layout = layout if layout is not None else Layout.from_mesh(v, t, labels)
        self.gaps = Spacing(self.layout) if spacing else None
        self.names = [
            "tx",
            "ty",
            "tz",
            "pitch",
            "yaw",
            "roll",
            "incisors",
            "corner",
            "back",
        ]
        if mode != "turn":
            self.names += ["anterior", "posterior", "differential"]
        if mode == "lift":
            self.names += ["lift", "flare", "vertical"]
        if np.max(abs(self.apply(self.coefficients()) - v)) > 1.0e-6:
            raise ValueError("Check rest binding")

    def coefficients(self):
        return np.zeros(len(self.names))

    def matrices(self, b):
        if b.shape != (len(self.names),) or not np.isfinite(b).all():
            raise ValueError("Check chain controls")
        lay = self.layout
        s = np.sign(lay.slots)
        r = abs(lay.slots) - 1
        anterior = np.array([1.0, 1.0, 0.94, 0.48, 0.12, 0.0, 0.0])[r]
        base = np.array([0.63, 1.0, 0.36, 0.0, 0.0, 0.0, 0.0])[r]
        corner = np.array([0.0, 0.20, 1.0, 0.54, 0.08, 0.0, 0.0])[r]
        back = np.array([0.0, 0.0, 0.0, 0.62, 0.95, 1.0, 0.88])[r]
        rot = s * (
            0.38 * np.tanh(b[6] * 0.42) * base
            + 0.30 * np.tanh(b[7] * 0.5) * corner
            + 0.16 * np.tanh(b[8] * 0.5) * back
        )
        A = Rotation.from_euler("y", rot[:, None]).as_matrix()
        lift = np.zeros_like(rot)
        size = np.ones_like(rot)
        if self.mode != "turn":
            latent = (
                b[9] * anterior
                + b[10] * (1.0 - anterior)
                + b[11] * np.array([0.65, -0.7, -0.4, 0.0, 0.0, 0.0, 0.0])[r]
            )
            size = 1.0 + self.cap * np.tanh(latent * 0.55)
        A = A * size[:, None, None]
        if self.mode == "lift":
            lift = np.tanh(b[12] * 0.48) * 2.1 * (1.0 - base * 0.5 - anterior * 0.5)
            # Separate incisor tilt and length from overall scale. Bound
            # combined local vertical extension by the same size envelope.
            A[:, :, 1] *= ((1.0 + self.cap * np.tanh((latent + b[14]) * 0.55)) / size)[
                :, None
            ]
            A = (
                Rotation.from_euler(
                    "x", 0.22 * np.tanh(b[13] * 0.55) * anterior[:, None]
                ).as_matrix()
                @ A
            )
        h = lay.joints
        d = np.zeros_like(h)
        # March through material contacts. Map the next pivot with this
        # element before turning the next element around that same point.
        q = h.reshape(2, 7, 3)
        delta = np.diff(q, axis=1)
        increment = np.einsum("abij,abj->abi", A.reshape(2, 7, 3, 3)[:, :6], delta)
        d.reshape(2, 7, 3)[:, 1:] = np.cumsum(increment, axis=1)
        d += h[0]
        d[:, 1] += lift
        d -= np.einsum("bij,bj->bi", A, h)
        if self.gaps is not None:
            d = self.gaps.apply(A, d)
        R = Rotation.from_rotvec(0.09 * b[3:6]).as_matrix()
        A = R @ A
        d = d @ R.T + 3.0 * b[:3]
        return np.concatenate([A.transpose(0, 2, 1), d[:, None, :]], axis=1)

    def apply(self, b):
        return (
            self.layout.binding @ self.matrices(b).reshape(-1, 3) + self.layout.origin
        )

    def derivative(self, b):
        h = 0.00001
        E = np.eye(len(b)) * h
        J = np.stack(
            [(self.matrices(b + d) - self.matrices(b - d)) / (2 * h) for d in E],
            axis=-1,
        )
        return (self.layout.binding @ J.reshape(56, -1)).reshape(len(self.v), 3, -1)
