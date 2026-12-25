"""Fit one upper arch through its visible outlines in several fixed views.

A missing patch is matched to its nearest predicted boundary. At an overlap
between two crowns we must move the foreground surface, which can belong to
the neighbouring tooth. No estimated image centre or 2-D shift is applied.
"""

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from raster import raster


@dataclass
class Exposure:
    frame: object
    xy: np.ndarray
    expected: np.ndarray
    address: np.ndarray
    strength: np.ndarray
    count: int

    @classmethod
    def from_rays(cls, frame, obs, *, identity=1.0, exclusion=1.0, stride=1):
        if (
            obs.labels.shape != frame.shape[::-1]
            or not isinstance(stride, int)
            or not 1 <= stride <= 8
            or not 0 <= identity <= 6
            or not 0 <= exclusion <= 6
        ):
            raise ValueError("Check evidence weights or image grid")
        xys = []
        expected = []
        address = []
        strength = []
        count = 0
        for mask, weight, material in (
            (obs.positive, 1.0, 1),
            (obs.excluded, exclusion, 0),
            (obs.labels != 0, identity, None),
        ):
            if not weight:
                continue
            y, x = np.nonzero(mask[::stride, ::stride])
            if not len(x):
                continue
            x = x * stride
            y = y * stride
            if material == 1:
                count = len(x)
            codes = obs.labels[y, x] if material is None else np.full(len(x), material)
            xys.append(np.c_[x, y])
            expected.append(codes)
            address.append(np.full(len(x), material is None))
            strength.append(np.full(len(x), weight))
        if not count:
            raise ValueError("No visible enamel")
        return cls(
            frame,
            np.vstack(xys),
            np.concatenate(expected),
            np.concatenate(address),
            np.concatenate(strength),
            count,
        )

    def wrong(self, code):
        u = code[self.xy[:, 1], self.xy[:, 0]]
        return np.where(self.address, u, u != 0) != self.expected

    def energy(self, code):
        return float(self.strength[self.wrong(code)].sum() / self.count)

    def equations(
        self, v, t, label, basis, *, step=0.16, scale=1.5, nearest_only=False
    ):
        if (
            not 0.005 <= step <= 1
            or not step <= scale <= 30
            or basis.ndim != 3
            or basis.shape[:2] != v.shape
            or not np.isfinite(basis).all()
        ):
            raise ValueError("Check response units")
        index, bary, z = raster(self.frame.project(v), t, *self.frame.shape)
        code = np.where(index >= 0, label[index], 0)
        unseen = self.wrong(code)
        dim = basis.shape[-1]
        A = np.zeros((dim, dim))
        b = np.zeros(dim)
        if not unseen.any():
            return A, b, 0.0, 0
        # A discontinuity can be a silhouette, occlusion or the visible
        # intersection of a crown with gum. Approximate the last one by
        # assigning the nearer adjacent sample. Re-evaluate the exact ray
        # labels after every update rather than trusting this local model.
        edge, lo, hi = changes(code)
        front = np.where(z.ravel()[lo] >= z.ravel()[hi], lo, hi)
        hit = index.ravel()[front]
        if (hit < 0).any():
            raise ValueError("Missing edge surface")
        w = bary.reshape(-1, 2)[front]
        w = np.c_[1.0 - w.sum(1), w]
        tri = t[hit]
        lens = self.frame.lens
        if lens.inverse:
            w = w / (1 - lens.inverse * lens.project(v)[:, 2])[tri]
            w /= w.sum(1)[:, None]
        p = np.einsum("ni,nij->nj", w, v[tri])
        B = np.einsum("ni,nijk->njk", w, basis[tri])
        J = self.frame.differential(p) @ B * step
        if not np.isfinite(J).all():
            raise ValueError("Invalid contour velocity")
        # A positive and negative material constraint can use the same
        # projected border, irrespective of individual tooth identity.
        query = np.flatnonzero(unseen)
        ranks = np.where(self.address[query], self.expected[query], 0)
        a, c = code.ravel()[lo], code.ravel()[hi]
        ignored = 0
        for rank in np.unique(ranks):
            ii = query[ranks == rank]
            use = (a == rank) != (c == rank)
            if not use.any():
                ignored += len(ii)
                continue
            xy = self.xy[ii]
            tree = cKDTree(edge[use])
            dist, j = tree.query(xy)
            j = np.flatnonzero(use)[j]
            delta = xy - edge[j]
            direction = delta / dist[:, None]
            d = dist * step
            weights = self.strength[ii] / self.count
            # One term per contradicted ray. Downweight distant associations,
            # retaining the foreground owner and re-evaluating visibility.
            weights = weights / np.sqrt(1.0 + (d / scale) ** 2)
            if nearest_only:
                counts = np.bincount(j, minlength=len(edge))
                weights = weights / np.maximum(counts[j], 1)
            g = np.einsum("ni,nij->nj", direction, J[j])
            A += g.T @ (weights[:, None] * g)
            b += g.T @ (weights * d)
        return A, b, float(self.strength[query].sum() / self.count), ignored


def changes(code):
    if code.ndim != 2 or code.dtype.kind not in "iu":
        raise ValueError("Check ID buffer")
    w = code.shape[1]
    y, x = np.nonzero(code[:, 1:] != code[:, :-1])
    i, j = np.nonzero(code[1:] != code[:-1])
    t = y * w + x
    r = i * w + j
    return (
        np.vstack([np.c_[x + 0.5, y], np.c_[j, i + 0.5]]),
        np.r_[t, r],
        np.r_[t + 1, r + w],
    )


def center(v, t, labels):
    return np.mean([v[np.unique(t[labels == j])].mean(0) for j in [-1, 1]], axis=0)


class ArchFrame:
    """Shared pose and broad shape deviations around the front of the arch."""

    def __init__(self, v, t, labels, mode="rigid"):
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or t.ndim != 2
            or t.shape[1] != 3
            or t.dtype.kind not in "iu"
            or labels.shape != (len(t),)
            or not np.isfinite(v).all()
            or labels.dtype.kind not in "iu"
            or not len(t)
            or t.max() >= len(v)
            or t.min() < 0
            or not {-1, 1}.issubset(set(labels))
        ):
            raise ValueError("Invalid crown setup")
        if mode not in ("translation", "rigid", "similarity", "arch"):
            raise ValueError("Unknown placement")
        self.v = v
        self.center = center(v, t, labels)
        self.mode = mode
        self.names = ["tx", "ty", "tz"]
        fields = []
        if mode != "translation":
            self.names += ["pitch", "yaw", "roll"]
        if mode in ("similarity", "arch"):
            fields.append((v - self.center) * 0.048)
            self.names.append("size")
        if mode == "arch":
            x, y, z = (v - self.center).T
            blank = np.zeros_like(x)
            # Millimetre-scale modes evaluated continuously on crown and gum.
            width = x / 22.0
            front = np.exp(-0.5 * (x / 10.0) ** 2)
            side = 1.0 - front
            depth = np.tanh(-z / 18.0)
            height = y / 6.0
            for k, dx, dy, dz in [
                ("width", 1.3 * width, blank, blank),
                ("sagittal", blank, blank, depth * 2.7),
                ("curve", blank, blank, side * 2.0),
                ("cant", blank, side * 1.35, blank),
                ("height", blank, height * 0.78, blank),
                ("flare", blank, blank, -front * height * 0.9),
            ]:
                self.names.append(k)
                fields.append(np.column_stack([dx, dy, dz]))
        self.fields = np.stack(fields, axis=-1) if fields else None

    def coefficients(self):
        return np.zeros(len(self.names))

    def apply(self, b):
        if b.shape != (len(self.names),) or not np.isfinite(b).all():
            raise ValueError("Check coefficient vector")
        p = self.v - self.center
        if self.fields is not None:
            p = p + self.fields @ b[6:]
        if self.mode != "translation":
            p = Rotation.from_rotvec(b[3:6] * 0.09).apply(p)
        return p + self.center + b[:3] * 3.0

    def derivative(self, b):
        h = 0.00001
        E = np.eye(len(b)) * h
        return np.stack(
            [(self.apply(b + d) - self.apply(b - d)) / (2 * h) for d in E], axis=-1
        )


def fit(
    model,
    t,
    labels,
    views,
    *,
    iters=14,
    step=0.16,
    scale=1.5,
    regular=0.015,
    nearest_only=False,
    initial=None
):
    if not (views and 1 <= iters <= 200 and 0 < regular <= 10):
        raise ValueError("Check solve options")
    b = model.coefficients() if initial is None else initial.copy()
    history = []
    fine = 0
    for i in range(iters + 1):
        p = model.apply(b)
        B = model.derivative(b)
        A = np.eye(len(b)) * regular
        y = -b * regular
        stats = {}
        for name, obs in views.items():
            a, r, loss, lost = obs.equations(
                p, t, labels, B, step=step, scale=scale, nearest_only=nearest_only
            )
            A += a
            y += r
            stats[name] = dict(loss=loss, lost=lost)
        changes = np.linalg.solve(A, y)
        length = float(np.linalg.norm(B @ changes, axis=1).max())
        error = sum(row["loss"] for row in stats.values()) / len(stats)
        score = error + regular * float(b @ b) / len(views)
        history.append(
            dict(coeff=b.tolist(), measure=stats, peak=length, mean=error, score=score)
        )
        if length < 0.008:
            break
        # The average wrong sample is roughly halfway between neighbouring
        # edges. A full Newton step on that distance underestimates motion.
        # Once the largest move is below one sample the remaining
        # constraints are quantised. Decay the gain to avoid alternating
        # between two sides of the same sampled edge.
        fine = fine + 1 if length < step else 0
        gain = 1.38 if fine == 0 else max(0.065, 0.75 / (1.0 + 0.45 * fine))
        b = b + changes * min(gain, 2.4 / length)
    best = int(np.argmin([row["score"] for row in history]))
    coeff = np.asarray(history[best]["coeff"])
    return model.apply(coeff), dict(
        history=history,
        best=best,
        params=dict(zip(model.names, coeff.tolist(), strict=True)),
    )
