"""Follow the same surface neighbourhood across poses and cameras.

A strong single-view track may be a stationary texture inside a changing
shape. Test for conflicts in the only motion component that two cameras
both measure directly. Keep the 3D anchor independent of the candidate.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .flow import _contrast, _patch


def norm(v):
    return np.linalg.norm(v, axis=-1)


def _texture(im, step):
    v = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype("f")
    return cv2.GaussianBlur(v, (0, 0), max(0.4, 0.23 / step)) - cv2.GaussianBlur(
        v, (0, 0), 1.35 / step
    )


def _chips(im, p, grid):
    uv = (p[:, None] + grid).astype("f")
    a = cv2.remap(im, uv, None, cv2.INTER_LINEAR)
    a -= a.mean(1, keepdims=True)
    s = a.std(1)
    return a / np.maximum(s[:, None], 0.01), s


@dataclass(frozen=True)
class Markers:
    xy: np.ndarray
    travel: np.ndarray
    cycle: np.ndarray
    texture: np.ndarray
    alternative: np.ndarray
    contrast: np.ndarray
    certainty: np.ndarray

    @property
    def usable(self):
        return (
            (self.certainty >= 0.34)
            & (self.texture >= 0.44)
            & (self.contrast >= 1.05)
            & (self.texture > self.alternative + 0.055)
        )

    def select(self, mask):
        return Markers(*(v[mask] for v in vars(self).values()))


def detect(first, last, step, mask):
    """Bidirectional dense initialisation, subpixel sparse refinement.

    Recheck in a second frequency band and test nearby competing offsets.
    The scores are diagnostics, not calibrated posterior probabilities.
    Positions in pixels, travel and return drift in projected millimetres.
    """
    if (
        first.shape != last.shape
        or first.dtype != np.uint8
        or last.dtype != np.uint8
        or first.ndim != 3
        or first.shape[2] != 3
        or min(first.shape[:2]) < 64
        or mask.shape != first.shape[:2]
        or mask.dtype != bool
        or not 0.07 <= step <= 0.85
    ):
        raise ValueError("Check RGB, support and pitch")
    g, h = (_contrast(u) for u in (first, last))
    points = cv2.goodFeaturesToTrack(
        g, 7200, 0.000045, max(4, 1.64 / step), mask=mask.astype("u1"), blockSize=9
    )
    if points is None:
        raise ValueError("No visible texture")
    p = points.reshape(-1, 2)
    ori = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ori.setFinestScale(0)
    uv = ori.calc(g, h, None)
    vu = ori.calc(h, g, None)
    r = max(7, int(round(3.2 / step)))
    size = r * 2 + 1
    args = dict(
        winSize=(size, size),
        maxLevel=1,
        minEigThreshold=2e-5,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 48, 0.003),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )

    def sample(m, p):
        return cv2.remap(m, p[:, None].astype("f"), None, cv2.INTER_LINEAR).reshape(
            len(p), 2
        )

    q, valid, _ = cv2.calcOpticalFlowPyrLK(g, h, p, p + sample(uv, p), **args)
    back, ok, _ = cv2.calcOpticalFlowPyrLK(h, g, q, q + sample(vu, q), **args)
    cy = norm(back - p) * step

    def inside(t):
        return ((t > 2 * r + 2) & (t < np.array(g.shape[::-1]) - 2 * r - 3)).all(1)

    good = (valid.ravel() > 0) & (ok.ravel() > 0) & inside(p) & inside(q) & (cy < 0.9)
    p, q, cy = p[good], q[good], cy[good]
    if len(p) < 12:
        raise ValueError("Insufficient reversible tracks")
    a, ca = _patch(g, p, r)
    b, cb = _patch(h, q, r)
    corr = (a * b).mean(1)
    delta = (q - p) * step
    dist, ids = cKDTree(p * step).query(p * step, k=8)
    dev = norm(delta[ids[:, 1:]] - delta[:, None])
    dif = np.median(dev / (1 + 0.13 * dist[:, 1:]), axis=1)
    conf = (
        np.exp(-0.5 * ((cy / 0.39) ** 2 + (dif / 1.3) ** 2))
        * np.clip((corr - 0.28) / 0.51, 0, 1)
        * np.clip((np.minimum(ca, cb) - 2.5) / 6.0, 0, 1)
    )

    g, h = (_texture(u, step) for u in (first, last))
    w = max(4, int(round(3.2 / step)))
    grid = np.arange(-w, w + 1, max(1, w // 10), dtype="f")
    grid = np.stack(np.meshgrid(grid, grid), 2).reshape(1, -1, 2)
    a, ca = _chips(g, p, grid)
    b, cb = _chips(h, q, grid)
    score = (a * b).mean(1)
    # A translated patch must also beat its original location. Do not
    # compare a quiet candidate to itself.
    alt = np.where(norm(delta) > 1.65, (a * _chips(h, p, grid)[0]).mean(1), -1.0)
    for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        z = q + np.array([np.cos(angle), np.sin(angle)]) * (2.45 / step)
        alt = np.maximum(alt, (a * _chips(h, z, grid)[0]).mean(1))
    return Markers(p, delta, cy, score, alt, np.minimum(ca, cb), conf)


def rows(lens, p, travel, pitch):
    """Exact finite perspective constraints on 3D displacement.

    The unknown depth component changes magnification. Using the *measured
    end point* in this coefficient keeps the equation linear and exact.
    """
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or travel.shape != (len(p), 2)
        or not 0 < pitch < 10
        or not np.isfinite(p).all()
        or not np.isfinite(travel).all()
    ):
        raise ValueError("Check optical samples")
    z = lens.project(p)[:, 2]
    g = 1.0 - lens.inverse * z
    if np.any(g < 0.05):
        raise ValueError("Sample behind camera")
    return (
        lens.differential(p) * pitch
        + (travel[:, :, None] * lens.inverse / g[:, None, None]) * lens.R[2]
    )


@dataclass(frozen=True)
class View:
    points: np.ndarray
    axes: np.ndarray
    travel: np.ndarray
    zone: np.ndarray
    valid: np.ndarray

    def __post_init__(self):
        n = len(self.points)
        if (
            self.points.shape != (n, 3)
            or self.axes.shape != (n, 2, 3)
            or self.travel.shape != (n, 2)
            or self.zone.shape != (n,)
            or self.valid.shape != (n,)
            or self.valid.dtype != bool
            or not all(
                np.isfinite(u).all() for u in (self.points, self.axes, self.travel)
            )
            or np.any(norm(np.cross(self.axes[:, 0], self.axes[:, 1])) < 1e-5)
        ):
            raise ValueError("Check marker correspondences")


@dataclass(frozen=True)
class Matches:
    first: np.ndarray
    second: np.ndarray
    separation: np.ndarray
    axis: np.ndarray
    observed: np.ndarray
    budget: np.ndarray

    @property
    def gap(self):
        return abs(self.observed[:, 0] - self.observed[:, 1])

    @property
    def accepted(self):
        return self.gap <= self.budget


def compare(first, second, *, radius=3.0, noise=0.9):
    """Mutual nearest rest sites in the same region.

    The rest locations are approximate and the images need not depict the
    same performance. Do not fit or average them into an apparent consensus.
    """
    if not 0 < radius <= 20 or not 0 <= noise < 10:
        raise ValueError("Check pairing limits")
    a, b = first, second
    left, right = [np.flatnonzero(x.valid) for x in (a, b)]
    if not len(left) or not len(right):
        i = j = np.empty(0, int)
    else:
        d, y = cKDTree(b.points[right]).query(a.points[left])
        _, x = cKDTree(a.points[left]).query(b.points[right])
        take = (
            (d <= radius)
            & (x[y] == np.arange(len(left)))
            & (a.zone[left] == b.zone[right[y]])
        )
        i, j = left[take], right[y[take]]
    A, B = a.axes[i], b.axes[j]

    def normal(m):
        v = np.cross(m[:, 0], m[:, 1])
        return v / norm(v)[:, None]

    u = np.cross(normal(A), normal(B))
    keep = norm(u) > np.sin(np.deg2rad(22))
    i, j, u, A, B = i[keep], j[keep], u[keep], A[keep], B[keep]
    unit = u / np.maximum(1e-8, norm(u))[:, None]
    # Stable sign with respect to the world axis. Motion projected onto
    # this vector is independent of each ray's unobserved translation.
    axis = unit * np.sign(unit[np.arange(len(unit)), abs(unit).argmax(1)])[:, None]

    def scalar(m, t):
        return np.einsum("ni,nij,nj->n", axis, np.linalg.pinv(m), t)

    measured = np.c_[scalar(A, a.travel[i]), scalar(B, b.travel[j])]
    d = norm(a.points[i] - b.points[j])
    return Matches(i, j, d, axis, measured, noise + 0.22 * d)


def pairs(view, step, xy, *, lengths=(5.0, 11.0)):
    """Select short, roughly horizontal/vertical chords within a tissue patch.
    One nearby partner per direction and origin, avoiding long depth jumps.
    """
    lo, hi = lengths
    if (
        not 0 < lo < hi
        or not 0 < step < 5
        or xy.shape != (len(view.points), 2)
        or not np.isfinite(xy).all()
    ):
        raise ValueError("Check strain windows")
    ix = np.flatnonzero(view.valid)
    if len(ix) < 2:
        return np.empty((0, 3), int)
    v = xy[ix] * step
    i, j = ix[cKDTree(v).query_pairs(hi, output_type="ndarray")].T
    vec = (xy[j] - xy[i]) * step
    span = norm(vec)
    select = (
        (view.zone[i] == view.zone[j])
        & (span >= lo)
        & (norm(view.points[i] - view.points[j]) < 1.46 * span)
        & (abs(vec).max(1) >= 0.86 * span)
    )
    i, j, vec, span = i[select], j[select], vec[select], span[select]
    if not len(i):
        return np.empty((0, 3), int)
    axis = abs(vec).argmax(1)
    neg = vec[np.arange(len(axis)), axis] < 0
    a, b = np.where(neg, j, i), np.where(neg, i, j)
    key = 2 * a + axis
    cost = abs(span - 0.5 * (lo + hi)) + 2 * (1 - abs(vec).max(1) / span)
    order = np.lexsort((b, cost, key))
    choose = order[np.r_[True, np.diff(key[order]) > 0]]
    return np.c_[a, b, axis][choose]


def strain(start, end, chords):
    """Change in chord length as a percentage of its initial length."""
    if (
        start.shape != end.shape
        or start.ndim != 2
        or start.shape[1] not in (2, 3)
        or not np.isfinite(start).all()
        or not np.isfinite(end).all()
        or chords.ndim != 2
        or chords.shape[1] != 3
        or chords.dtype.kind not in "iu"
        or (
            len(chords)
            and (
                chords.min() < 0
                or chords[:, :2].max() >= len(start)
                or chords[:, 2].max() > 1
            )
        )
    ):
        raise ValueError("Check chord correspondence")
    i, j = chords[:, :2].T
    initial = norm(start[i] - start[j])
    if (initial < 1e-6).any():
        raise ValueError("Collapsed starting chord")
    return 100 * (norm(end[i] - end[j]) / initial - 1.0)
