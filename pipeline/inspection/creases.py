"""Directional skin fold checks in registered camera rays.

Locate possible creases on the photo only. Test their change separately with
surface normals, point maps and posed mesh. A weak reading stays unknown.
Image coordinates use y down. Camera normals use y up and z toward the lens.
"""

from dataclasses import dataclass
import numpy as np
import cv2
from scipy.ndimage import map_coordinates
from harness.expression_ridge import layers


def sample(data, uv):
    if data.ndim == 2:
        return map_coordinates(data, uv.T[::-1], order=1, mode="nearest")
    return np.stack([sample(v, uv) for v in data.transpose(2, 0, 1)], axis=1)


def peaks(rgb, step, zone, *, threshold=0.18):
    """x,y, across direction x,y, contrast support and width parameter in mm."""
    step = float(step)
    if (
        rgb.shape[:2] != zone.shape
        or not 0.03 <= step <= 1.0
        or not 0.0 < threshold <= 1.0
    ):
        raise ValueError("Check scale and comparison zone")
    rows = []
    for r, a, nx, ny in layers(rgb, step):
        if r < 0.9 * step:
            continue
        y, x = np.nonzero((a >= threshold) & zone)
        if not len(x):
            continue
        pt = np.stack([x, y], 1)
        n = np.stack([nx[y, x], ny[y, x]], 1)

        def ev(k):
            return sample(a, pt + n * k * (r / step))

        use = (ev(0.51) <= a[y, x]) & (ev(-0.51) < a[y, x])
        rows.append(np.c_[pt, n, a[y, x], np.full(len(x), r)][use])
    if not rows:
        return np.empty((0, 6))
    f = np.vstack(rows)
    f = f[np.argsort(-f[:, 4], kind="stable")]
    taken = np.zeros(rgb.shape[:2], "u1")
    keep = []
    for x, y, nx, ny, a, r in f:
        if taken[int(y), int(x)]:
            continue
        keep.append((x, y, nx, ny, a, r))
        cv2.circle(taken, (int(x), int(y)), max(1, int(round(0.58 * r / step))), 1, -1)
    return np.asarray(keep).reshape(-1, 6)


@dataclass
class Profile:
    turn: np.ndarray
    sag: np.ndarray
    good: np.ndarray

    def change(self, other):
        return Profile(
            other.turn - self.turn, other.sag - self.sag, self.good & other.good
        )


def section(reading, step, pts):
    """Signed angle and depth sag across each track at two-bank samples.

    A groove just deepening in place has positive angle and positive sag.
    The two measurements use different band widths. No amplitude conversion
    or point scale is fitted to the mesh.
    """
    if pts.ndim != 2 or pts.shape[1] != 6 or not np.isfinite(pts).all() or step <= 0:
        raise ValueError("Check track coordinates")
    N, Z, K = reading.normal, reading.z, reading.valid
    if N.shape != Z.shape + (3,) or Z.shape != K.shape:
        raise ValueError("Mismatched fields")
    x = pts[:, :2]
    n = pts[:, 2:4]
    r = pts[:, 5]
    if np.any(r <= 0) or not np.allclose((n * n).sum(1), 1.0, atol=0.001):
        raise ValueError("Invalid width or direction")

    def angle(z):
        nn = sample(N, x + n * (r * z / step)[:, None])
        return np.rad2deg(np.arctan2(np.sum(n * nn[:, :2] * [1, -1], axis=1), nn[:, 2]))

    turn = angle(-1.3) - angle(1.3)
    u = n * (r * 1.6 / step)[:, None]
    sag = (sample(Z, x + u) + sample(Z, x - u)) * 0.5 - sample(Z, x)
    ok = K & (N[:, :, 2] > 0.24) & np.isfinite(Z) & np.isfinite(N).all(2)
    mask = cv2.distanceTransform(
        np.pad(ok.astype("B"), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )[1:-1, 1:-1]
    good = (sample(mask, x) > r * 1.7 / step + 1) & np.isfinite(turn) & np.isfinite(sag)
    return Profile(turn, sag, good)


def group(first, second, mesh, *, floor, tolerance):
    """Separate support for a change from the response of the sculpt.

    first and second are two readings of the same imagery. Agreement is a
    sensitivity test, not independent confirmation.
    """
    a, u = first
    c, v = second
    z, w = mesh
    signals = (a + c) * 0.5
    support = u & v & (np.abs(a - c) <= np.maximum(tolerance, 0.72 * abs(signals)))
    changes = support & (abs(signals) >= floor) & (a * c > 0)
    active = changes & w
    projected = np.sign(signals) * z
    ratio = np.divide(projected, np.maximum(1.0e-6, abs(signals)))
    labels = np.full(len(z), "weak", dtype="<U12")
    labels[changes & ~w] = "unavailable"
    labels[active] = "close"
    labels[active & (ratio < 0.52)] = "deficit"
    labels[active & (ratio > 1.8)] = "excess"
    labels[active & (ratio < -0.2)] = "opposed"
    quiet = support & (np.maximum(abs(a), abs(c)) < 0.55 * floor)
    labels[quiet & w & (abs(z) > floor * 1.8)] = "spurious"

    def median(vals):
        return float(np.median(vals)) if len(vals) else None

    stats = dict(
        total=len(z),
        usable=int(active.sum()),
        supported=int(changes.sum()),
        positive=int(np.sum(active & (signals > 0.0))),
        negative=int(np.sum(active & (signals < 0.0))),
        observed=median(abs(signals[active])),
        mesh=median(projected[active]),
        median_absolute_error=median(abs(signals[active] - z[active])),
        coverage=int(active.sum()) / max(1, int(changes.sum())),
        quiet=int(quiet.sum()),
        quiet_seen=int(np.sum(quiet & w)),
        both=median(np.abs(a[active] - c[active])),
        seen=int(np.sum(u & v)),
        counts={str(k): int(np.sum(labels == k)) for k in np.unique(labels)},
    )
    return stats, labels, signals


def compared(plates, step, points):
    """Require paired rest/action normals and points at the chosen width."""
    if len(plates) != 3 or any(len(group) != 2 for group in plates):
        raise ValueError("Need two photo pairs and one mesh pair")
    readings = []
    for src, dst in plates:
        first = section(src, step, points)
        event = section(dst, step, points)
        readings.append(first.change(event))
    result = {}
    for key, floor, tolerance in [("turn", 3.0, 2.4), ("sag", 0.045, 0.055)]:
        rows = [(getattr(item, key), item.good) for item in readings]
        stats, labels, signal = group(*rows, floor=floor, tolerance=tolerance)
        result[key] = dict(
            stats=stats, labels=labels, signal=signal, value=rows[-1][0], raw=rows
        )
    return result


def shape_check(plates, points, step):
    """Test the shoulder of each groove and cross-sections along its tangent.

    These bank positions are never used as observations in the linear
    height correction. Tangent checks catch fitting isolated samples well
    by producing little dents in a smooth crease.
    """
    t = points
    outcomes = {}
    for name in ["shoulders", "continuity"]:
        variants = []
        for sign in (-1.0, 1.0):
            p = t.copy()
            if name == "shoulders":
                p[:, 5] *= 1.75 if sign > 0 else 0.60
            else:
                p[:, 0] -= 0.66 * t[:, 3] * sign / step
                p[:, 1] += 0.66 * t[:, 2] * sign / step
            variants.append(p)
        records = []
        for pair in plates:

            def angular(p):
                first, last = [section(o, step, p) for o in pair]
                return first.change(last)

            a, b = map(angular, variants)
            if name == "shoulders":
                value = np.r_[a.turn, b.turn]
                valid = np.r_[a.good, b.good]
            else:
                c = angular(t)
                value = c.turn - 0.5 * (a.turn + b.turn)
                valid = a.good & b.good & c.good
            records.append((value, valid))
        (a, ga), (b, gb), (m, gm) = records
        ref = (a + b) * 0.5
        keep = ga & gb & (abs(a - b) <= np.maximum(2.6, 0.65 * abs(ref)))
        n = keep & gm

        def q(row):
            return float(np.percentile(abs(row[n]), 75)) if np.any(n) else None

        outcomes[name] = dict(
            total=len(a),
            usable=int(n.sum()),
            supported=int(keep.sum()),
            coverage=float(n.sum() / max(1, int(keep.sum()))),
            observed=q(ref),
            mesh=q(m),
            error=q(m - ref),
        )
    return outcomes


def compatibility(turn, sag, points):
    """Flag optical depth inconsistent with turning angle. Never fit these as heights.

    For a shallow groove, slope times half-span bounds depth to first order.
    Use a permissive screen and keep disputed observations separately.
    """
    both = np.isin(
        turn["labels"], ["deficit", "opposed", "close", "excess", "unavailable"]
    ) & np.isin(sag["labels"], ["deficit", "opposed", "close", "excess", "unavailable"])
    a, z = turn["signal"], sag["signal"]
    scale = points[:, 5] * 1.6 * np.tan(np.deg2rad(np.clip(np.abs(a), 0, 80)) * 0.5)
    agree = both & (np.sign(z) == np.sign(a)) & (abs(z) < 0.08 + 4.0 * scale)
    return dict(
        sufficient=bool(both.sum() >= 24 and agree.sum() >= 0.65 * both.sum()),
        both=int(both.sum()),
        consistent=int(agree.sum()),
        disputed=int(np.sum(both & ~agree)),
    )
