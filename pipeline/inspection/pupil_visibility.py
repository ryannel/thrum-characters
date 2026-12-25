"""Separate a dark-pixel measurement from inference about a partly hidden pupil.

Work in a crop disclosed by the original detector. Retain the raw record on
every failure. A recovered ellipse is a diagnostic hypothesis only.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from inspection.pupil_anchor import probe


@dataclass
class Witness:
    record: dict
    dark: np.ndarray
    disturbed: np.ndarray
    kept: np.ndarray
    refused: np.ndarray


def size_ellipse(points):
    """Fit an ellipse in physical units. Reject extreme extrapolation."""
    if len(points) < 20:
        return None
    try:
        center, axes, angle = cv2.fitEllipseDirect(points.astype("f"))
    except cv2.error:
        return None
    if (
        not (0.45 < min(axes) <= max(axes) < 5.8)
        or not np.isfinite([*axes, *center, angle]).all()
    ):
        return None
    a = np.deg2rad(angle)
    return (
        np.asarray(center),
        np.asarray(axes) * 0.5,
        np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]),
    )


def coordinates(model, p):
    c, r, R = model
    return (p - c) @ R.T / r


def energy(model, p):
    k = coordinates(model, p)
    rho = np.linalg.norm(k, axis=1)
    g = np.linalg.norm(k / model[1], axis=1)
    return (rho - 1.0) * rho / np.maximum(g, 1.0e-7)


def stats(model):
    c, r, R = model
    return dict(
        center=c.tolist(),
        radii=r.tolist(),
        axes=R.tolist(),
        area=float(np.pi * np.prod(r)),
        ratio=float(min(r) / max(r)),
    )


def classify(kept, step):
    """Reject fits whose centre or area depends on a single segment."""
    if (
        not 0.03 <= step <= 0.25
        or kept.ndim != 2
        or kept.shape[1] != 2
        or not np.isfinite(kept).all()
    ):
        raise ValueError("Check border rays")
    a = kept * step
    model = size_ellipse(a)
    if model is None:
        return dict(status="short_arc", samples=len(kept))
    keep = np.ones(len(a), bool)
    for _ in range(3):
        error = abs(energy(model, a))
        keep = error < max(1.35 * step, 2.4 * np.median(error))
        trial = size_ellipse(a[keep])
        if trial is None:
            return dict(status="ambiguous", samples=len(kept))
        model = trial
    field = stats(model)
    x, y = coordinates(model, a[keep]).T
    # Bin in normalized ellipse angle. Counts of nearby pixel samples do not
    # stand in for independent support on the other side.
    bins = (np.arctan2(y, x) / (2.0 * np.pi) * 24).astype(float)
    ranks = np.floor(bins).astype(int) % 24
    sectors = np.unique(ranks)
    gap = int(np.max(np.diff(np.r_[sectors, sectors[0] + 24])) - 1)
    r = abs(energy(model, a[keep]))
    summary = dict(
        ellipse=field,
        samples=len(a),
        accepted=int(keep.sum()),
        bins=len(sectors),
        gap=gap,
        p90=float(np.quantile(r, 0.9)),
    )
    if (
        len(sectors) < 15
        or gap > 8
        or keep.mean() < 0.7
        or summary["p90"] > max(0.18, 1.8 * step)
    ):
        return dict(summary, status="limited")
    # Delete one overlapping 60 degree sector at a time.
    variants = []
    for i in range(0, 24, 2):
        test = size_ellipse(a[keep][(ranks - i) % 24 >= 4])
        if test is None:
            return dict(summary, status="unstable")
        variants.append(stats(test))
    shift = max(np.linalg.norm(np.array(t["center"]) - model[0]) for t in variants)
    size = max(abs(t["area"] / field["area"] - 1.0) for t in variants)
    summary.update(center_change=float(shift), area_change=size)
    return dict(
        summary, status="consistent" if shift <= 0.16 and size <= 0.16 else "unstable"
    )


def challenge(record, points, step):
    """A clipped pupil can look stable under small deletions.

    Include rejected residuals in this challenge. If removing any 135
    degree wedge still leaves a half-turn of observations, can the rest
    support a very different centre or size? A failure withholds the
    marker, without claiming there was a physical occluder.
    """
    if record["status"] != "consistent":
        return
    row = record["ellipse"]
    c = np.asarray(row["center"])
    model = (c, np.asarray(row["radii"]), np.asarray(row["axes"]))
    a = points * step
    x, y = coordinates(model, a).T
    ranks = np.floor(np.arctan2(y, x) * 12.0 / np.pi).astype(int) % 24
    diffs = []
    for i in range(24):
        keep = (ranks - i) % 24 >= 9
        if len(np.unique(ranks[keep])) < 12:
            continue
        test = size_ellipse(a[keep])
        if test is None:
            record["status"] = "undefined_sector"
            return
        diffs.append(
            (
                np.linalg.norm(test[0] - c),
                abs(np.pi * np.prod(test[1]) / row["area"] - 1.0),
            )
        )
    record["challenges"] = len(diffs)
    if not diffs:
        record["status"] = "incomplete"
        return
    shift, size = np.max(diffs, axis=0)
    record.update(sector_shift=float(shift), sector_change=float(size))
    if shift > 0.24 or size > 0.23:
        record["status"] = "sector_sensitive"


def evidence(rgb, step, claim=None, *, wide=True):
    raw = probe(rgb, step)
    if claim is not None and any(v != claim[k] for k, v in raw.items()):
        raise ValueError("Original crop or detector changed")
    empty = np.zeros(rgb.shape[:2], bool)
    blank = np.empty((0, 2))
    if raw["status"] != "supported":
        return Witness(
            dict(status="no_anchor", reason=raw["status"]), empty, empty, blank, blank
        )
    center = np.array(raw["xy"])
    mono = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    z = cv2.GaussianBlur(mono, (0, 0), 0.095 / step)
    masks = []
    for rec in raw["trials"]:
        if not rec["candidates"]:
            continue
        point = rec["candidates"][0]
        _, ids, corners, cents = cv2.connectedComponentsWithStats(
            (z < rec["level"]).astype("B")
        )
        j = int(np.argmin(np.sum((cents - point["xy"]) ** 2, axis=1)))
        if not j or abs(corners[j, 4] * step**2 - point["area"]) > 0.0001:
            raise ValueError("Lost target component")
        masks.append(ids == j)
    dark = min(masks, key=lambda t: abs(t.sum() * step**2 - raw["area"]))
    # Reject rays reaching a white reflection or an unusually large positive
    # luminance transition. The latter also removes some lid boundaries.
    y, x = np.indices(mono.shape)
    radial = np.hypot(x - center[0], y - center[1]) * step
    inner = mono[dark]
    ref = np.percentile(mono[(radial > 2.0) & (radial <= 3.3)], 50.0)
    lo = np.percentile(inner, 20.0)
    white = (np.min(rgb, 2) > 153) & (mono > 169)
    contrast = (mono > np.clip(lo + 1.50 * (ref - lo), 105.0, 199.0)) & (
        np.min(rgb, 2) > 87.0
    )
    glare = white | contrast
    kernel = 2 * max(1, round(0.20 / step)) + 1
    disturbed = (
        cv2.dilate(
            glare.astype("B"),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel)),
        )
        > 0
    )
    angles = np.arange(128) * 2.0 * np.pi / 128.0
    axes = np.c_[np.cos(angles), np.sin(angles)]
    r = np.arange(0.0, 3.85, 0.02)
    xy = (center + axes[:, None, :] * (r / step)[None, :, None]).astype("f")
    if np.min(xy) < 0.0 or np.any(xy > np.array(rgb.shape[1::-1]) - 1):
        return Witness(dict(status="truncated"), dark, disturbed, blank, blank)

    def data(a):
        return cv2.remap(a.astype("f"), xy, None, cv2.INTER_LINEAR)

    values = data(z)
    possible = data(disturbed) > 0.12
    main = data(dark) > 0.42
    # Follow the outer edge of the connected core. A concentrated glint in
    # the middle may leave a hole but must not supply a pupil boundary.
    end = len(r) - 1 - np.argmax(main[:, ::-1], axis=1)
    nr = np.arange(len(end))
    dv = np.gradient(values, axis=1)
    near = (np.abs(np.arange(len(r))[None, :] - end[:, None]) <= 14) & (r > 0.20)
    at = np.argmax(np.where(near, dv, -1.0e6), axis=1)
    at = np.clip(at, 1, len(r) - 2)
    a, b, c = (dv[nr, at + i] for i in [-1, 0, 1])
    peak = np.clip(0.5 * (a - c) / np.minimum(a - 2.0 * b + c, -1.0e-9), -0.5, 0.5)
    pts = center + axes * ((r[at] + 0.02 * peak) / step)[:, None]
    open_ = (
        main.any(1) & (end > 10) & (end < len(r) - 20) & (at >= 11) & (at < len(r) - 14)
    )
    high = np.any(
        possible & (abs(np.arange(len(r))[None, :] - at[:, None]) <= 10), axis=1
    )
    edge = (
        values[nr, np.minimum(at + 11, len(r) - 1)] - values[nr, np.maximum(at - 11, 0)]
    )
    good = open_ & ~high & (edge >= 14.0) & (b > 0.45)
    record = classify(pts[good] - center, step)
    record.update(
        anchor=center.tolist(),
        raw_area=raw["area"],
        pixel_area=float(dark.sum() * step**2),
        reflection=int((high & open_).sum()),
        arcs=int(good.sum()),
        rays=len(angles),
    )
    if "ellipse" in record:
        ideal = coordinates(
            (
                np.asarray(record["ellipse"]["center"]),
                np.asarray(record["ellipse"]["radii"]),
                np.asarray(record["ellipse"]["axes"]),
            ),
            (np.stack([x, y], 2) - center) * step,
        )
        model = (ideal**2).sum(2) <= 1.0
        unexplained = (dark ^ model) & ~disturbed
        record.update(
            lit=float((disturbed & model).sum() * step**2),
            miss=float(unexplained.sum() * step**2),
            registered=(
                center + np.asarray(record["ellipse"]["center"]) / step
            ).tolist(),
        )
        if record["status"] == "consistent" and (
            record["miss"] > 0.23 * record["ellipse"]["area"]
            or (model & dark).sum() < 0.85 * dark.sum()
        ):
            record["status"] = "contradicted"
    if wide:
        challenge(record, pts[good] - center, step)
    return Witness(record, dark, disturbed, pts[good], pts[~good])
