"""Neutral and active profile targets in mm, X lateral, Y superior, Z anterior.
Preserve frontal placement at rest. A common sagittal motion must explain
all complete readings for a gesture. Alternative cameras are sensitivity
tests on correlated data.
"""

import numpy as np
from scipy import sparse
from base import ramp
from inspection.outline_motion import frame
from harness.sliding_contact import separate, Bounds


def identify(parts):
    """Solve only directions spanned by the calibrated observations."""
    if not parts:
        raise ValueError("Missing readings")
    a, b = [np.asarray(z, float) for z in zip(*parts)]
    if (
        a.ndim != 2
        or a.shape[1] not in (1, 2)
        or b.shape != (len(a),)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Check profile observations")
    q, _, rank, s = np.linalg.lstsq(a, b, rcond=1.0e-5)
    if rank < len(q) or s[-1] < 0.3 * np.sqrt(len(parts) / a.shape[1]):
        raise ValueError("Insufficient profile leverage")
    return np.r_[np.zeros(3 - len(q)), q]


def targets(book, cal, groups, p, *, neutral_view="smile"):
    # Predict a single sagittal motion from several camera projections.
    # Preserve the frontal y in the neutral, and use neutral relative
    # movements of the same view to drive expression targets.
    def site(k, t):
        return p[k][groups[t]].mean(0)

    mats = {}

    def add(key, mat, rhs):
        mats.setdefault(key, []).append((mat, rhs))

    for sample, row in book["cases"].items():
        label, k = sample.rsplit("_")
        if label not in p:
            continue
        if k not in ("left", "right"):
            raise ValueError("Expected a profile")
        side = 1 if k == "right" else -1
        ref = row["measures"]["photo"]
        if not ref["complete"]:
            continue
        for mode, cam in cal.items():
            r = row["measures"][mode]
            if not r["complete"]:
                continue

            def project(q):
                return (
                    cam[k].differential(q)[:, 1:]
                    * np.array([[side], [1.0]])
                    * row["receipt"]["pitch"]
                )

            goal = ref["main"]
            cur = r["main"]
            neutral = frame(r["rest"])[1][0]
            if label == neutral_view:
                for t, field in [("upper", "neutral"), ("lower", "lower")]:
                    obs = (neutral @ project(site("rest", t)))[1]
                    add(("rest", t), [obs], goal[field] - cur[field])
            for t, delta in (
                (
                    "nose",
                    [
                        goal["nose_dx"] - cur["nose_dx"],
                        goal["nose_dy"] - cur["nose_dy"],
                    ],
                ),
                ("upper", [cur["back"] - goal["back"], cur["rise"] - goal["rise"]]),
            ):
                A = project(site(label, t))
                for u, v in zip(A, delta):
                    add((label, t), u, v)
    for name in p:
        for t in (("upper", "lower") if name == "rest" else ("nose", "upper")):
            if (name, t) not in mats:
                raise ValueError("Insufficient coverage for " + name + " " + t)
    return {key: identify(parts) for key, parts in mats.items()}


def weights(names, state):
    """Exclusive expression keys interpolate the rest and measured fields."""
    if not names or names[0] != "rest" or len(set(names)) != len(names):
        raise ValueError("Check field order")
    k = np.array([0.0, *[state.get("Detail " + i.title(), 0.0) for i in names[1:]]])
    if not np.isfinite(k).all() or min(k) < -1.0e-6 or k.sum() > 1.00001:
        raise ValueError("Expected an exclusive blend of calibrated poses")
    k[0] = 1.0 - k.sum()
    return k


def active_region(b, seam):
    if (
        b.ndim != 2
        or b.shape[1] != 3
        or np.shape(seam) != (3,)
        or not np.isfinite(b - seam).all()
    ):
        raise ValueError("Check registration")
    x, y, z = (b - seam).T
    return (abs(x) < 54) & (y > -44) & (y < 55) & (z > -48)


def fields(
    b, seam, groups, drives, names, *, span=1.0, length=1.0, lift=1.0, back=0.98
):
    """Interpolate smooth goals on the neutral skin. Solve clearance later.
    The lower active lip inherits only the neutral identity displacement.
    Do not infer motion behind an occluder from an upper-lip observation.
    """
    if not all(0.3 <= v <= 1.6 for v in (span, length, lift, back)):
        raise ValueError("Check field scale")
    mobile = active_region(b, seam)
    x, y, z = (b - seam).T
    gate = (
        ramp(51.0, 29.0, abs(x))
        * ramp(-41.0, -26.0, y)
        * ramp(52.0, 43.0, y)
        * ramp(-46.0, -25.0, z)
    )
    sites = ["nose", "upper", "lower"]
    cen = np.array([b[groups[t]].mean(0) for t in sites])
    radii = np.array([[11.0, 8.0, 12.0], [19.0, 9.0, 13.0], [18.0, 9.0, 12.0]]) * length

    def weight(v):
        d = (v[:, None, :] - cen) / radii
        return np.exp(-0.5 * np.sum(d * d, axis=2))

    w = weight(b) * gate[:, None]
    M = np.array([w[groups[t]].mean(0) for t in sites])
    if not np.isfinite(M).all() or np.linalg.cond(M) > 30:
        raise ValueError("Degenerate material supports")

    def field(name):
        a = np.array([drives.get((name, t), np.zeros(3)) for t in sites], dtype=float)
        if a.shape != (3, 3) or not np.isfinite(a).all():
            raise ValueError("Check field motion")
        if name != "rest":
            a[1:, 2] *= back
            for i, t in enumerate(sites[1:]):
                a[i + 1] += drives[("rest", t)] * span
            a[1, 1] *= lift
        else:
            a *= span
        return w @ np.linalg.solve(M, a)

    fld = np.array([field(k) for k in names])
    if np.abs(fld[:, ~mobile]).max(initial=0.0) > 1.0e-6:
        raise ValueError("Outside edited area")
    return fld


def cuts(p, tri, pairs, operator, margin=0.22):
    """Lift trial triangle crossings to constraints on coarse vertices.

    The first rows correspond to the movable mesh. Other surfaces
    participate in contact as fixed geometry in this evaluated pose.
    """
    if (
        not sparse.issparse(operator)
        or operator.shape[0] > len(p)
        or operator.shape[1] < 1
        or not np.isfinite(operator.data).all()
    ):
        raise ValueError("Check subdivision operator")
    ids = np.unique(tri[pairs])
    mask = np.zeros(operator.shape[0], bool)
    mask[ids[ids < len(mask)]] = True
    sub = operator[mask].tocsr()
    if not sub.nnz:
        raise ValueError("Collision outside the editable region")
    bounds = separate(p, tri, pairs, mask, margin=margin)
    jac = bounds.rows @ sparse.kron(sub, sparse.eye(3), format="csr")
    return Bounds(jac.tocsr(), bounds.floor)
