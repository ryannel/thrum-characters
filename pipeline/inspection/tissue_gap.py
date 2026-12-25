"""Opposing tissue margins in physical sections, with surface provenance.

In a local material frame, x crosses the opening, y is superior and z
anterior. Distances are in the plane of the cut. A diagonal path can
still exist in 3D. Test visibility and actual intersections independently.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class Cut:
    # Each row represents a point on a mesh edge. Consecutive pairs of
    # rows are the end points of a line segment across one triangle.
    sites: np.ndarray
    bary: sparse.csr_matrix

    def __post_init__(self):
        if (
            self.sites.ndim != 2
            or self.sites.shape[1] != 2
            or not len(self.sites)
            or len(self.sites) % 2
            or self.bary.shape[0] != len(self.sites)
            or not np.isfinite(self.sites).all()
        ):
            raise ValueError("Check section")

    def segments(self):
        return self.sites.reshape(-1, 2, 2)


def sections(p, faces, x):
    """Cut a set of triangles with the plane at x. Half-open at a vertex."""
    tr = p[faces, 0]
    hits = (tr.min(1) <= x) & (tr.max(1) > x)
    if not hits.any():
        return None
    ids = faces[hits]
    left = tr[hits] <= x
    crossed = left != np.roll(left, -1, axis=1)
    a = ids[crossed]
    b = np.roll(ids, -1, axis=1)[crossed]
    w = (x - p[a, 0]) / (p[b, 0] - p[a, 0])
    rows = sparse.csr_matrix(
        (
            np.stack((1.0 - w, w), axis=1).ravel(),
            np.stack((a, b), axis=1).ravel(),
            np.arange(0, 2 * len(a) + 1, 2),
        ),
        shape=(len(a), len(p)),
    )
    return Cut(rows @ p[:, 1:], rows)


def closest(a, b):
    """Pair of nearest points in disjoint cuts. Also detect crossing in plane."""

    def solve(u, v):
        start, end = v.segments().transpose(1, 0, 2)
        step = end - start
        dist = u.sites[:, None, :] - start
        weight = np.clip(
            np.einsum("ijk,jk->ij", dist, step)
            / np.maximum(1e-16, (step * step).sum(1)),
            0.0,
            1.0,
        )
        delta = dist - weight[:, :, None] * step
        d2 = (delta * delta).sum(2)
        i, j = np.unravel_index(d2.argmin(), d2.shape)
        t = weight[i, j]
        return d2[i, j], (int(i) // 2, float(i % 2)), (int(j), float(t))

    def cross(x, y):
        return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]

    q = a.segments()
    r = b.segments()
    u = (q[:, 1] - q[:, 0])[:, None]
    v = r[:, 1] - r[:, 0]
    p = r[:, 0] - q[:, None, 0]
    c = cross(u, v)
    i, j = np.nonzero(np.abs(c) > 1e-13)
    t = cross(p[i, j], v[j]) / c[i, j]
    s = cross(p[i, j], u[i, 0]) / c[i, j]
    pos = np.flatnonzero((t >= 0) & (t <= 1) & (s >= 0) & (s <= 1))
    if len(pos):
        k = pos[0]
        return 0.0, (int(i[k]), float(t[k])), (int(j[k]), float(s[k]))
    d, ia, ib = solve(a, b)
    e, jb, ja = solve(b, a)
    return (np.sqrt(d), ia, ib) if d <= e else (np.sqrt(e), ja, jb)


def point(cut, ix):
    j, t = ix
    return (1.0 - t) * cut.sites[2 * j] + t * cut.sites[2 * j + 1]


def stencil(cut, ix):
    j, t = ix
    return (1.0 - t) * cut.bary[2 * j] + t * cut.bary[2 * j + 1]


def channel(a, b, pitches):
    """Width of a straight passage in the specified viewing directions.

    Positive means the projected superior and inferior margins separate.
    A negative value indicates overlap, not physical penetration.
    """
    pitches = np.asarray(pitches, float)
    if pitches.ndim != 1 or not len(pitches) or not np.isfinite(pitches).all():
        raise ValueError("Check directions")
    z = np.deg2rad(pitches)
    R = np.stack((np.cos(z), -np.sin(z)))
    return (a.sites @ R).min(0) - (b.sites @ R).max(0)


def margins(t, band):
    """Split an annotated mesh into two disjoint patches of opposing tissue.

    Column zero is distance in material rings from the inner rim, column
    one is signed arc coordinate about a corner. Negative is superior.
    """
    if (
        t.ndim != 2
        or t.shape[1] != 3
        or t.dtype.kind not in "ui"
        or t.size == 0
        or band.ndim != 2
        or band.shape[1] != 2
        or t.min() < 0
        or t.max() >= len(band)
        or not np.isfinite(band).all()
    ):
        raise ValueError("Check faces and margin coordinates")
    b = band[t].mean(axis=1)
    m = (b[:, 0] >= 0) & (b[:, 0] <= 6.0)
    return t[m & (b[:, 1] < 0)], t[m & (b[:, 1] > 0)]


def measure(p, faces, xs, pitches):
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or np.ndim(xs) != 1
        or not len(xs)
        or not np.isfinite(xs).all()
        or len(faces) != 2
    ):
        raise ValueError("Check cut coordinates")
    out = []
    for x in xs:
        a, b = [sections(p, t, x) for t in faces]
        rec = {"x": float(x)}
        if a is not None and b is not None:
            d, ia, ib = closest(a, b)
            g = channel(a, b, pitches)
            j = g.argmax()
            rec.update(
                gap=float(d),
                upper=point(a, ia).tolist(),
                lower=point(b, ib).tolist(),
                width=float(g[j]),
                pitch=float(pitches[j]),
            )
        out.append(rec)
    return out
