"""Can a single local range correction reconcile these two registered views?

Compare a 1D displacement along the second camera's rays with an unconstrained
2D offset in the first camera. Fit and check on disjoint, alternating blocks.
A diagnostic only. Both hypotheses preserve the original signed discrepancy.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from inspection.coherence import translation
from inspection.detail import cosine, band, photo_signal
from inspection.projection import unit


@dataclass(frozen=True)
class Rays:
    front: object
    side: object
    plane: object
    xyz: np.ndarray
    step: float

    def along(self, depth):
        out = self.side.project(self.xyz)
        out[:, 2] += depth
        return self.plane.clip(self.front.project(self.side.back(out)))[:, :2]

    def direction(self):
        difference = self.along(1.0) - self.along(-1.0)
        return unit(difference), np.linalg.norm(difference, axis=1) * 0.5 * self.step


def at(image, xy):
    if len(xy) == 0:
        return image[:0, 0]
    if len(xy) > 24000:
        return np.concatenate(
            [at(image, z) for z in np.array_split(xy, 1 + len(xy) // 24000)]
        )
    return cv2.remap(
        image, xy[:, 0].astype("f"), xy[:, 1].astype("f"), cv2.INTER_LINEAR
    ).reshape(len(xy), *image.shape[2:])


def depth_test(
    side,
    front,
    valid,
    zone,
    reference,
    other,
    plane,
    xyz,
    *,
    limit=6.0,
    floor=0.009,
    bound=9.0
):
    """side is sampled on the front plane at xyz. Move only along side rays."""
    if (
        xyz.shape != valid.shape + (3,)
        or not np.isfinite(xyz[valid]).all()
        or bound < 0.5
    ):
        raise ValueError("Check stereo locations")
    step = plane.step
    summary = translation(side, front, valid, zone, step, limit=limit, floor=floor)
    if "dx_mm" not in summary:
        return dict(shift=summary, status=summary["status"])
    y, x = np.nonzero(valid & zone)
    cell = max(2, round(3.0 / step))
    fit = (x // cell + y // cell) % 2 == 0
    rays = Rays(reference, other, plane, xyz[y, x], step)
    axis, sensitivity = rays.direction()
    if np.median(sensitivity) < 0.08:
        return dict(shift=summary, status="parallel")
    origin = np.c_[x, y]
    if np.percentile(np.linalg.norm(rays.along(0.0) - origin, axis=1), 95) > 0.1:
        raise ValueError("Inconsistent source projection")
    delta = np.array([summary["dx_mm"], summary["dy_mm"]])
    perpendicular = float(
        np.median(np.abs(axis[:, 0] * delta[1] - axis[:, 1] * delta[0]))
    )
    a = side[y, x]
    b = front[y, x]
    valid8 = valid.astype("f")
    work = Rays(reference, other, plane, xyz[y[fit], x[fit]], step)

    def score(d):
        xy = work.along(d)
        mask = at(valid8, xy) > 0.98
        if mask.sum() < 0.82 * len(mask):
            return -2.0
        return cosine(a[fit][mask], at(front, xy[mask]))

    depths = np.linspace(-bound, bound, 2 * int(np.ceil(bound / 0.25)) + 1)
    scores = np.array([score(d) for d in depths])
    k = np.argmax(scores - 0.00002 * depths**2)
    d = float(depths[k])
    free = origin + delta / step
    along = rays.along(d)
    use = (~fit) & (at(valid8, free) > 0.98) & (at(valid8, along) > 0.98)
    if use.sum() < max(40, 0.67 * (~fit).sum()):
        return dict(shift=summary, status="insufficient")
    original = cosine(a[use], b[use])
    depth = cosine(a[use], at(front, along[use]))
    moved = cosine(a[use], at(front, free[use]))
    strong = max(depth, moved) >= 0.45
    if not strong:
        status = "ambiguous"
    elif original >= max(depth, moved) - 0.08:
        status = "consistent"
    elif depth >= moved - 0.085 and depth > original + 0.12:
        status = "depth_limit" if abs(d) >= bound - 0.26 else "depth_possible"
    elif moved > depth + 0.14 and moved > original + 0.14 and perpendicular >= 0.60:
        status = "offset_limit" if summary["near_limit"] else "transverse"
    else:
        status = "ambiguous"
    return dict(
        status=status,
        shift=summary,
        coverage=float(use.sum() / (~fit).sum()),
        depth_limit_mm=bound,
        range_mm=d,
        sensitivity=float(np.median(sensitivity)),
        cross_mm=perpendicular,
        original=original,
        depth=depth,
        free=moved,
        count=int(use.sum()),
        fit_depth=float(scores[k]),
    )


def reproject(front, side, reference, other, base, rotated, a, b):
    """Use a fixed rest or moving scaffold for visibility and camera correspondence."""
    uv = front.pixels()
    photo_xy = (uv - (np.array(front.size) - 1) * 0.5) * (
        front.step / front.pitch
    ) + front.center
    src = np.dstack((photo_xy, np.where(base.part == 1, base.depth, 0)))
    xyz = reference.back(src)
    if not np.isfinite(xyz).all():
        raise ValueError("Invalid scaffold")
    where = side.clip(other.project(xyz.reshape(-1, 3))).reshape(xyz.shape)
    x, y, z = where.astype("f").transpose(2, 0, 1)

    def pull(item):
        return cv2.remap(item.astype("f"), x, y, cv2.INTER_LINEAR)

    accept = (base.part == 1) & (base.normal[:, :, 2] > 0.37) & a[0].valid & a[1].valid
    valid = (
        (rotated.part == 1) & (rotated.normal[:, :, 2] > 0.37) & b[0].valid & b[1].valid
    )
    accept &= (pull(valid) > 0.99) & (
        abs(pull(np.where(valid, rotated.depth, 0)) - z) < 0.85
    )
    na = unit(a[0].normal + a[1].normal)
    nb = (
        pull(unit(b[0].normal + b[1].normal))
        @ other.R.astype("f")
        @ reference.R.T.astype("f")
    )
    return xyz, accept, na, nb, pull


def signals(normal, rgb, valid, step, scale):
    return dict(
        normal=band(normal, valid, step, scale),
        photo=photo_signal(rgb, valid, step, scale),
    )


def epipolar(front, reference, other, marks, target):
    """Minimum disagreement in front-plane mm for each pair of landmarks."""
    px = np.asarray(marks, float)
    q = np.asarray(target, float)
    if (
        px.shape != q.shape
        or px.ndim != 2
        or px.shape[1] != 2
        or not np.isfinite(px + q).all()
    ):
        raise ValueError("Check pixel landmarks")
    p = other.back(np.c_[q, np.zeros(len(q))])
    rays = Rays(reference, other, front, p, front.step)
    axis, sensitivity = rays.direction()
    delta = (front.uv(px) - rays.along(0.0)) * front.step
    cross = delta[:, 1] * axis[:, 0] - delta[:, 0] * axis[:, 1]
    return np.where(sensitivity > 0.08, cross, np.nan)
