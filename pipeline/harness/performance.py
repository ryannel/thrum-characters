"""Neutral-relative facial action fitting on a calibrated 52-channel rig.

All geometric lengths are millimetres. Point displacements use *image*
directions (right, down), at the reference inter-pupil scale. The solver
never rescales or translates a jaw, eye, or patch independently.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear
from harness.cranial import LIP, EYE
from harness.elastic import limit_operator
from lip_rings import BOOTH


def fraction(xy):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    if s[-1] < 1.0e-7 or not np.isfinite(s[-1]):
        raise ValueError("Degenerate contour")
    return s / s[-1]


@dataclass
class Samples:
    points: np.ndarray
    labels: np.ndarray
    op: sparse.csr_matrix
    weight: np.ndarray

    def sample(self, v):
        return self.op @ v

    def target(self, delta):
        return delta[self.points]

    def error(self, residual):
        d = np.linalg.norm(residual, axis=1)
        return {
            k: round(float(np.sqrt(np.mean(d[self.labels == k] ** 2))), 3)
            for k in np.unique(self.labels).tolist()
        } | {"all": round(float(np.sqrt(np.mean(d**2))), 3)}


def samples(v, rings, lens, marks):
    """Fixed material anchors, with one location for each curve sample."""
    pos = lens.project(v)
    xy = pos[:, :2]
    pts = []
    labels = []
    factors = []
    ix = []
    j = []
    w = []

    def add(label, key, ids, weights, factor):
        i = len(pts)
        labels.append(label)
        pts.append(key)
        factors.append(factor)
        ix.extend([i] * len(ids))
        j.extend(ids)
        w.extend(weights)

    def curve(name, indices, keys, gain, loop):
        # Length parameterization is frozen at rest. The visible lip border
        # can slide, so give the inner rim less weight towards the corners.
        src = fraction(xy[indices])
        dst = fraction(marks[keys])
        for a, (key, t) in enumerate(zip(keys, dst)):
            if (a == 0 and loop) or a == len(keys) - 1:
                continue
            b = np.clip(src.searchsorted(t), 1, len(src) - 1)
            alpha = (t - src[b - 1]) / max(src[b] - src[b - 1], 1.0e-9)
            add(
                name,
                key,
                indices[b - 1 : b + 1],
                [1 - alpha, alpha],
                gain * (0.66 if a >= len(keys) - 2 else 1.0),
            )

    if rings.shape != (2, 28) or marks.shape != (478, 2):
        raise ValueError("Check rig landmarks")
    for side, (lips, eye, ring, tags) in enumerate(zip(LIP, EYE, rings, BOOTH)):
        for row, keys in enumerate(lips):
            top = row % 2 == 0
            idx = tags[[7, 6, 2, 2][row]]
            indices = idx[:12] if top else idx[19:10:-1]
            curve(
                ("lip", "rim")[row // 2], indices, keys, 1.0 if row < 2 else 1.24, side
            )
        add("corner", lips[0][-1], [tags[2, 11]], [1.0], 1.9)
        for k, indices in enumerate((ring[:14], ring[np.r_[0, 27:12:-1]])):
            curve("lid", indices, eye[k], 0.84, k)
        add("lid", eye[0][-1], [ring[13]], [1.0], 0.64)
    for label, idx, key, gain in (
        ("nose", 135, 6, 0.45),
        ("nose", 294, 4, 0.79),
        ("nose", 317, 2, 0.81),
        ("jaw", 747, 152, 1.87),
    ):
        add(label, key, [idx], [1.0], gain)
    from conform import mirror

    m = mirror()
    for idx, keys, gain, label in (
        (7086, (98, 327), 0.87, "nose"),
        (7449, (148, 377), 0.6, "jaw"),
        (11901, (149, 378), 0.44, "jaw"),
    ):
        for u, i in zip((m[idx], idx), keys):
            add(label, i, [u], [1.0], gain)
    for label, keys, gain in (
        ("brow", [107, 66, 105, 63, 70, 336, 296, 334, 293, 300], 0.73),
        ("cheek", [205, 187, 50, 123, 425, 411, 280, 352], 0.70),
    ):
        # Average near the visible skin, not the inner lining. These
        # landmarks are less reliable than strong anatomical contours.
        for key in keys:
            dist = np.linalg.norm(xy - marks[key], axis=1)
            band = np.argsort(dist)[:45]
            face = band[pos[band, 2] > pos[band, 2].max() - 14.0]
            nbr = face[:4]
            weight = np.exp(-0.5 * ((dist[nbr] - dist[nbr].min()) / 18.0) ** 2)
            add(label, key, nbr, weight / weight.sum(), gain)
    op = sparse.csr_matrix((w, (ix, j)), shape=(len(pts), len(v)))
    return Samples(np.array(pts), np.array(labels), op, np.array(factors))


def bounded(A, b, w, names, prior, regular=2.0, pairs=3.0, huber=2.0, iterations=6):
    """Solve a small box-constrained robust regression with linked sides."""
    n = len(names)
    if (
        len(set(names)) != n
        or A.shape != (len(b), 2, n)
        or b.shape != (len(w), 2)
        or prior.shape != (n,)
        or not all(np.isfinite(a).all() for a in (A, b, w, prior))
        or np.any(w < 0)
        or regular <= 0
        or huber <= 0
        or pairs < 0
        or iterations < 1
    ):
        raise ValueError("Invalid observations or controls")
    D = np.eye(n)
    rows = [
        D[i] - D[names.index(k[:-4] + "Right")]
        for i, k in enumerate(names)
        if k.endswith("Left") and k[:-4] + "Right" in names
    ]
    B = np.vstack([D * regular, np.array(rows).reshape(-1, n) * pairs])
    rhs = np.r_[np.clip(prior, 0.0, 1.0) * regular, np.zeros(len(rows))]
    robust = np.ones(len(w))
    for step in range(iterations):
        weight = w * np.sqrt(robust)
        M = (A * weight[:, None, None]).reshape(-1, n)
        t = (b * weight[:, None]).ravel()
        result = lsq_linear(
            np.vstack((M, B)),
            np.r_[t, rhs],
            bounds=(0.0, 1.0),
            method="bvls",
            tol=1.0e-8,
        )
        if not result.success:
            raise ValueError(result.message)
        err = np.linalg.norm(A @ result.x - b, axis=1)
        robust = np.minimum(1.0, huber / np.maximum(err, 1.0e-6))
    return result.x


def basis(data, cam):
    v = data["limit"]
    bank = samples(v, data["rings"], cam, data["marks"])
    L = limit_operator(data["q"], len(v))
    p = bank.sample(v)
    op = bank.op @ L
    d = np.stack([op @ field for field in data["fields"]], axis=-1)
    A = cam.differential(p) @ d * data["pitch"]
    return bank, p, d, A


def solve(
    data,
    cam,
    system,
    delta,
    prior,
    regular=2.0,
    pairs=3.0,
    huber=2.0,
    restrain=True,
    guide=None,
):
    names = data["names"].tolist()
    bank, p, d, A = system
    b = bank.target(delta)
    selected = []
    closed = (delta[14, 1] - delta[13, 1]) < 1.6
    fixed = np.zeros(len(names))
    scales = np.ones(len(names))
    if guide is not None:
        if "jawOpen" in guide:
            fixed[names.index("jawOpen")] = guide["jawOpen"]
        elif closed:
            fixed[names.index("jawOpen")] = 0.0
        if guide.get("blink"):
            fixed[names.index("eyeBlinkLeft")] = fixed[names.index("eyeBlinkRight")] = (
                1.0
            )
        for key, gain in guide.get("maxima", {}).items():
            if not 0 <= gain <= 1:
                raise ValueError("Check control limits")
            for i, k in enumerate(names):
                if k.startswith(key):
                    scales[i] = gain
    for i, k in enumerate(names):
        if fixed[i] or scales[i] == 0:
            continue
        if guide is not None:
            if k == "jawOpen" and (closed or "jawOpen" in guide):
                continue
            if guide.get("blink") and not k.startswith("brow"):
                continue
            if closed and k.startswith(
                ("mouthUpperUp", "mouthLowerDown", "mouthFunnel", "mouthShrugUpper")
            ):
                continue
        if k.startswith(
            ("eyeLook", "tongue", "jawLeft", "jawRight", "mouthLeft", "mouthRight")
        ):
            continue
        if k == "mouthClose":
            continue
        if (
            restrain
            and (k in ("jawForward", "cheekPuff") or k.startswith("mouthPress"))
            and prior[i] < 0.14
        ):
            continue
        if k.startswith(("eyeWide", "eyeBlink")) and prior[i] < 0.08:
            continue
        selected.append(i)
    if not np.all((fixed >= 0) & (fixed <= 1)):
        raise ValueError("Check fixed control values")
    channels = [names[i] for i in selected]
    # The lip seal acts relative to the jaw, with the same driver weight.
    H = np.diag(scales)[:, selected]
    if closed:
        H[names.index("mouthClose")] = H[names.index("jawOpen")]
    x = bounded(
        A @ H,
        b - A @ fixed,
        bank.weight,
        channels,
        prior[selected] / scales[selected],
        regular,
        pairs,
        huber,
    )
    weights = fixed + H @ x
    weights[weights < 0.01] = 0.0

    def prediction(u):
        return (cam.project(p + d @ u) - cam.project(p))[:, :2] * data["pitch"]

    return dict(
        controls={k: round(float(t), 5) for k, t in zip(names, weights) if t},
        measured=bank.error(b),
        detector=bank.error(prediction(prior) - b),
        error=bank.error(prediction(weights) - b),
        sealed=bool(closed),
    )
