"""Map one dental row into its opponent and seat the result in the bind pose.

The only settling degree of freedom is one shared rest translation of the
lower assembly, in mm. It follows the original jaw in every tested pose.
No crown has an independent animation offset.
"""

import numpy as np
from scipy.spatial import ConvexHull
from harness.crown_chain import Spacing
from harness.separation import project


def transfer(top, b, low, spacing=True):
    src = top.layout
    mat = top.matrices(b)
    A = mat[:, :3].transpose(0, 2, 1)
    d = mat[:, 3]
    # At the corresponding sites of the mandibular arch, carry each rigid
    # neighbourhood in the same frame. A separate gingiva gets its own weights.
    delta = low.origin - src.origin
    h = d - delta + np.einsum("kij,j->ki", A, delta)
    if spacing:
        fix = Spacing(low)
        aligned = fix.apply(A, h)
        # Recenter the result on the two anterior contacts.
        h = aligned - ((aligned - h)[[0, 7]]).mean(0)
    return (
        low.binding @ np.concatenate([mat[:, :3], h[:, None]], axis=1).reshape(-1, 3)
        + low.origin
    )


def fit_bite(arc, upper, lower):
    v = arc.rest.copy()
    v[~arc.moving] = upper
    v[arc.moving] = lower
    return v


def contact_pairs(arc, tree, v):
    pairs = tree.pairs(v)
    sides = arc.moving[arc.tri[:, 0]][pairs]
    opposite = sides[:, 0] != sides[:, 1]
    core = (arc.material[pairs] == 8).sum(1) != 1
    same = ~opposite & core
    bad = pairs[opposite]
    reverse = sides[opposite, 1]
    bad[reverse] = bad[reverse, ::-1]
    return bad, pairs[same]


def support(a, b):
    # For intersecting convex hulls the minimum translation to separate
    # them is normal to a supporting facet of the difference polytope.
    if any(
        p.ndim != 2 or p.shape[1] != 3 or len(p) < 4 or not np.isfinite(p).all()
        for p in (a, b)
    ):
        raise ValueError("Check convex supports")
    a = a[ConvexHull(a).vertices]
    b = b[ConvexHull(b).vertices]
    points = (a[:, None] - b[None]).reshape(-1, 3)
    h = ConvexHull(points)
    row = h.equations[np.argmax(h.equations[:, 3])]
    n = -row[:3]
    gap = float((a @ n).min() - (b @ n).max())
    if abs(gap - row[3]) > 1.0e-6:
        raise ValueError("Check separating plane")
    return n, gap


def separate(arc, tree, v, poses, *, margin=0.045, limit=1.6, max_iter=10):
    if (
        not poses
        or not 0 < margin <= limit
        or not 1 <= max_iter <= 50
        or v.shape != arc.rest.shape
        or not np.isfinite(v).all()
    ):
        raise ValueError("Check bite constraints")
    rows = []
    floors = []
    x = np.zeros(3)
    current = [(p[arc.idx], arc.placement(p)) for p in poses.values()]
    d = v - arc.rest
    for _ in range(max_iter):
        count = 0
        for base, Q in current:
            q = base + arc.motion(d, Q)
            now = q.copy()
            now[arc.moving] += x @ Q
            hits, self_hits = contact_pairs(arc, tree, now)
            if len(self_hits):
                raise ValueError("Check within-row contacts")
            if not len(hits):
                continue
            for i, j in np.unique(arc.slots[hits], axis=0):
                if not i or not j:
                    raise ValueError("Check gingiva conflict")
                u = np.unique(arc.tri[arc.slots == i])
                w = np.unique(arc.tri[arc.slots == j])
                n, gap = support(now[u], now[w])
                rows.append(n[None] @ Q.T)
                floors.append(np.array([margin - gap + (x @ Q) @ n]))
                count += 1
        if count == 0:
            z = v.copy()
            z[arc.moving] += x
            return z, x, len(rows)
        x = project(np.zeros(3), np.eye(3), np.vstack(rows), np.hstack(floors))
        if np.linalg.norm(x) > limit:
            raise ValueError("Excessive bite change")
    raise ValueError("Bite could not settle")
