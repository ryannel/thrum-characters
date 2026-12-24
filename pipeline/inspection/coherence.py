"""Cross-camera diagnostics in a rest chart, deliberately outside the fit.

Offsets are *never* returned as correspondences to a solver. A single
translation chosen on alternate blocks is a test of registration sensitivity.
The unshifted observation remains the actual measurement.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from inspection.detail import band, cosine, rms
from inspection.measure import support
from inspection.score import rounded
from inspection.projection import draw
from raster import interp, raster, sample


@dataclass(frozen=True)
class Surface:
    xyz: np.ndarray
    valid: np.ndarray
    step: float

    @classmethod
    def from_chart(cls, points, tri, plane, mask, step):
        # The supplied chart uses pixel centres in xy and an exterior depth
        # along z. Sample only unambiguous exterior skin cells.
        if (
            plane.shape != points.shape
            or points.shape[1] != 3
            or mask.ndim != 2
            or not np.isfinite(plane).all()
            or step <= 0.0
        ):
            raise ValueError("Check surface")
        hit, bc, _ = raster(plane, tri, *mask.shape[::-1])
        valid = (hit >= 0) & mask
        return cls(interp(points, tri, hit, bc), valid, step)

    def lift(self, pair, v, t):
        """Project the camera onto a fixed neutral surface. Compare changes
        on fixed rays, including the component towards the viewing direction.
        """
        screen = draw(pair.camera, pair.plane, v, t, np.ones(len(t), dtype="u1"))
        local = pair.plane.clip(pair.camera.project(self.xyz[self.valid]))
        xy = local[:, :2]
        good = (xy > 1).all(1) & (xy < np.asarray(pair.plane.size) - 2).all(1)
        good &= abs(local[:, 2] - sample(screen.depth, xy)) < 1.6
        good &= sample(screen.normal[:, :, 2], xy) > 0.35
        valid = np.zeros_like(self.valid)
        valid[self.valid] = good

        def pull(x):
            dest = np.zeros((*self.valid.shape,) + x.shape[2:], dtype=x.dtype)
            dest[self.valid] = sample(x, xy)
            return dest

        photos = []
        normals = []
        for i, p in enumerate((pair.rest, pair.live)):
            rgb = pull(p)
            a, b = [r[i] for r in pair.reference]
            valid &= pull((a.valid & b.valid).astype("B")) != 0
            # Camera rotation removes roll and changes the vector basis
            # into the same actor coordinates. A scalar RGB patch stays separate.
            world = (a.normal + b.normal) @ pair.camera.R.astype("f") * 0.5
            normals.append(pull(world))
            photos.append(rgb)
        return Sheet(np.stack(photos), np.stack(normals), valid, self.step)


@dataclass(frozen=True)
class Sheet:
    rgb: np.ndarray
    normals: np.ndarray
    valid: np.ndarray
    step: float

    def signals(self, scale):
        def bp(x):
            return band(x, self.valid, self.step, scale)

        n, q = [bp(s) for s in self.normals]
        r, e = [
            bp(np.log(np.maximum(11.0, p.astype("f") @ np.float32([0.35, 0.49, 0.16]))))
            for p in self.rgb
        ]
        return dict(
            photo_rest=r, photo_pose=e, normal_rest=n, normal_pose=q, turn=q - n
        )


def translation(a, b, good, zone, step, limit=6.0, floor=0.009):
    """Test a local shift with a deterministic spatial validation partition.

    The exact score uses the complete common support. The search uses only
    alternating 3 mm blocks. A peak that does not repeat off those blocks
    is explicitly marked unresolved. No shifted score replaces the baseline.
    """
    if (
        a.shape != b.shape
        or a.shape[:2] != good.shape
        or good.shape != zone.shape
        or good.dtype != bool
        or zone.dtype != bool
        or not 0.0 < step <= limit
        or not np.isfinite(a + b).all()
    ):
        raise ValueError("Invalid pair or region")
    limit_pix = int(np.floor(limit / step))
    height, width = good.shape
    valid = good & zone
    y, x = np.nonzero(valid)
    out = dict(
        coverage=rounded(valid.sum() / max(1, int(zone.sum()))),
        area_mm2=rounded(valid.sum() * step**2),
        limit=limit,
    )
    if min(len(x), out["area_mm2"] * 4) < 115 or out["coverage"] < 0.14:
        return dict(out, status="insufficient")
    scale = max(2, round(3.0 / step))
    learn = ((x // scale + y // scale) % 2) == 0
    if min(learn.sum(), (~learn).sum()) < 40:
        return dict(out, status="insufficient")
    ua, ub = rms(a[y, x]), rms(b[y, x])
    exact = cosine(a[y, x], b[y, x])
    out.update(exact=rounded(exact), strength=[rounded(ua), rounded(ub)])
    if min(ua, ub) < floor:
        return dict(out, status="weak")
    x0 = max(0, x.min() - limit_pix)
    x1 = min(width, x.max() + limit_pix + 1)
    y0 = max(0, y.min() - limit_pix)
    y1 = min(height, y.max() + limit_pix + 1)
    aa = a[y0:y1, x0:x1].astype("f")
    bb = b[y0:y1, x0:x1].astype("f")
    target = good[y0:y1, x0:x1].astype("f")
    if aa.ndim == 2:
        aa, bb = aa[..., None], bb[..., None]
    mask = np.zeros_like(target)
    mask[y[learn] - y0, x[learn] - x0] = 1.0

    def cross(field, temp):
        src = cv2.copyMakeBorder(
            field,
            limit_pix,
            limit_pix,
            limit_pix,
            limit_pix,
            cv2.BORDER_CONSTANT,
            value=0.0,
        )
        return cv2.matchTemplate(src, temp, cv2.TM_CCORR)

    numerator = cross(bb * target[..., None], aa * mask[..., None])
    left = cross(target, mask * np.sum(aa**2, axis=2))
    right = cross((bb**2).sum(2) * target, mask)
    count = cross(target, mask)
    score = np.where(
        count >= learn.sum() * 0.82,
        numerator / np.maximum(np.sqrt(np.maximum(0.0, left * right)), 1.0e-7),
        -2.0,
    )
    gy, gx = np.mgrid[-limit_pix : limit_pix + 1, -limit_pix : limit_pix + 1]
    # Prefer the nearest of identical peaks and disregard the search corners.
    score[(gx**2 + gy**2) > limit_pix**2] = -2.0
    ij = np.unravel_index(
        (score - 0.00012 * (gx**2 + gy**2) * step**2).argmax(), score.shape
    )
    dx, dy = int(gx[ij]), int(gy[ij])
    ok = (~learn) & (y + dy >= 0) & (x + dx >= 0) & (y + dy < height) & (x + dx < width)
    ok[ok] = good[y[ok] + dy, x[ok] + dx]
    if ok.sum() < 0.7 * (~learn).sum():
        return dict(out, status="insufficient")
    z = a[y[ok], x[ok]]
    before = cosine(z, b[y[ok], x[ok]])
    moved = cosine(z, b[y[ok] + dy, x[ok] + dx])
    meaningful = (
        moved > 0.5 and moved - before > 0.18 and np.hypot(dx, dy) * step > 0.75
    )
    state = "offset" if meaningful else "consistent" if exact > 0.57 else "ambiguous"
    return dict(
        out,
        status=state,
        validation_pixels=int(ok.sum()),
        dx_mm=rounded(dx * step),
        dy_mm=rounded(dy * step),
        near_limit=bool(np.hypot(dx, dy) >= limit_pix - 1),
        fit_score=rounded(score[ij]),
        test_before=rounded(before),
        test_shifted=rounded(moved),
    )


def scan(first, second, regions, scale=0.84):
    if first.step != second.step:
        raise ValueError("Mixed scales")
    step = first.step
    a = first.signals(scale)
    b = second.signals(scale)
    good = support(first.valid & second.valid, step, 2.4 * scale)
    results = {}
    for name, zone in regions.areas():
        detail = {}
        for k in a:
            floor = 0.004 if k.startswith("photo") else 0.012
            detail[k] = translation(a[k], b[k], good, zone, step, floor=floor)
        photo, normal = detail["photo_pose"], detail["normal_pose"]
        status = detail["turn"]["status"]
        if photo["status"] == normal["status"] == "offset":
            distance = np.hypot(
                photo["dx_mm"] - normal["dx_mm"], photo["dy_mm"] - normal["dy_mm"]
            )
            if distance < 1.5:
                status = "two_cues"
        results[name] = dict(state=status, signals=detail)
    return results
