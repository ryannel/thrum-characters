"""Cross-check upper tooth order without identifying any seam as a fixed point.

The two rays to the lower extremes of a complete crown share a tangent
plane through the cameras, even when they touch different enamel. For
incomplete outlines, proximity to a lip or another tooth weakens the
inference. Record this for each witness. Never fill a hidden contour.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from .silhouette_rays import Frontier


def slot(number, shift):
    """The row runs ... -2,-1,+1,+2 ... . There is no tooth zero."""
    if (
        not isinstance(number, (int, np.integer))
        or not isinstance(shift, (int, np.integer))
        or number == 0
    ):
        raise ValueError("Check signed rank and displacement")
    pos = abs(number) + shift
    return int(np.sign(number)) * int(pos if pos > 0 else pos - 1)


def native(mat, xy):
    return xy @ mat[:, :2].T + mat[:, 2]


def distance(valid, step):
    if valid.ndim != 2 or valid.dtype != bool or not 0.02 <= step <= 0.5:
        raise ValueError("Check crop and sampling")
    full = np.pad(valid.astype("B"), 1)
    return (
        cv2.distanceTransform(full, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        * step
    )


@dataclass(frozen=True)
class Edge:
    xy: np.ndarray
    inverse: np.ndarray
    clearance: np.ndarray
    flags: tuple
    lower: np.ndarray | None = None

    def witness(self, xy):
        point = native(self.inverse, xy)
        x, y = np.rint(point).astype(int)
        h, w = self.clearance.shape
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("Witness off image")
        margin = float(self.clearance[y, x])
        weak = list(self.flags)
        if margin <= 0.48:
            weak.append("lip or crop edge")
        if self.lower is not None and self.lower[y, x] <= 0.48:
            weak.append("lower teeth nearby")
        return dict(xy=point.tolist(), native=xy.tolist(), margin=margin, weak=weak)


def outline(mask, affine, clearance, flags=(), lower=None):
    if lower is not None and (
        lower.shape != mask.shape or not np.isfinite(lower).all() or np.min(lower) < 0
    ):
        raise ValueError("Check occluder distance")
    if (
        mask.ndim != 2
        or mask.dtype != bool
        or mask.shape != clearance.shape
        or np.shape(affine) != (2, 3)
        or not np.isfinite(affine).all()
        or abs(np.linalg.det(affine[:, :2])) < 1.0e-6
        or not np.isfinite(clearance).all()
        or np.min(clearance) < 0
    ):
        raise ValueError("Bad tooth outline")
    curves = cv2.findContours(
        mask.astype("B"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]
    if not curves:
        return None
    curve = max(curves, key=cv2.contourArea)
    area = cv2.contourArea(curve)
    if area < 4.0 or len(curve) < 5:
        return None
    pts = curve[:, 0, :]
    if np.any(pts == 0) or np.any(pts == np.array(mask.shape[::-1]) - 1):
        flags = (*flags, "clipped by crop")
    if any(cv2.contourArea(v) > area * 0.05 for v in curves if v is not curve):
        flags = (*flags, "fragmented")
    return Edge(
        native(affine, pts.astype(float)),
        cv2.invertAffineTransform(affine.astype(float)),
        clearance,
        tuple(flags),
        lower,
    )


def support(first, second, cameras, pivot):
    if len(cameras) != 2:
        raise ValueError("Expected a camera pair")
    a, b = cameras
    c = cameras[a]
    if c.inverse <= 0:
        raise ValueError("Expected perspective cameras")
    model = Frontier(
        {k: v.size for k, v in cameras.items()},
        {a: first.xy, b: second.xy},
        c.focal / c.inverse,
        pivot=pivot,
        up=(0.0, -1.0, 0.0),
    )
    val = model.evaluate(cameras)
    if not val["valid"][0] or val["vertical"][0] < 0.6:
        return None
    marks = [
        edge.witness(val[key][0]) for edge, key in zip((first, second), ("a", "b"))
    ]
    return dict(
        vertical=float(val["vertical"][0]),
        delta=float(val["error"][0]),
        heights=val["supports"][0].tolist(),
        marks=marks,
        weak=any(m["weak"] for m in marks),
        lip_risk=any(set(m["weak"]) - {"lower teeth nearby"} for m in marks),
    )


def candidates(first, second, cameras, pivot, ranks, offsets=(-2, -1, 0, 1, 2)):
    """Pair from the anchoring view to each trial, retaining unavailable ranks."""
    if (
        len(ranks) < 3
        or not all(slot(a, 1) == b for a, b in zip(ranks, ranks[1:]))
        or 0 not in offsets
    ):
        raise ValueError("Expected ordered adjacent ranks and a baseline")
    series = {}
    for shift in offsets:
        row = {}
        for i in ranks:
            other = slot(i, shift)
            value = None
            if i in first and other in second:
                value = support(first[i], second[other], cameras, pivot)
            if value is not None:
                value.update(other=other)
            row[i] = value
        series[shift] = row
    return series


def compare(series, shift, *, strict=False, lip_only=False):
    """Score only the same adjacent rank pairs in both alternatives.

    Absolute errors test placement. The first difference tests shape,
    and has no sensitivity to common translation along the comparison
    direction. A favourable shape score cannot clear a placement miss.
    """
    if not shift or set(series[0]) != set(series[shift]):
        raise ValueError("Check alternatives")
    rows = [series[0], series[shift]]
    ranks = list(rows[0])
    if not all(slot(a, 1) == b for a, b in zip(ranks, ranks[1:])):
        raise ValueError("Ranks reordered")
    risk = "lip_risk" if lip_only else "weak"
    ok = [
        n
        for n in ranks
        if all(
            d[n] is not None and (not (strict or lip_only) or not d[n][risk])
            for d in rows
        )
    ]
    pairs = [(i, j) for i, j in zip(ranks, ranks[1:]) if i in ok and j in ok]
    result = dict(ranks=ok, pairs=pairs, shift=shift, status="insufficient")
    if len(pairs) < 2:
        return result

    def rms(a):
        if not np.isfinite(a).all():
            raise ValueError("Invalid support")
        return np.sqrt(np.mean(np.square(a), axis=1)).tolist()

    absolute = rms([[d[i]["delta"] for i in ok] for d in rows])
    step = rms([[d[j]["delta"] - d[i]["delta"] for i, j in pairs] for d in rows])
    return dict(result, status="measured", absolute=absolute, step=step)


def votes(rows):
    """A robustness check over correlated trials. These are not independent votes."""
    m = [r for r in rows if r["status"] == "measured"]
    out = dict(attempts=len(rows), measured=len(m))
    if not m:
        return out
    for name in ("step", "absolute"):
        values = np.array([r[name] for r in m])
        advantage = values[:, 1] - values[:, 0]
        out[name] = dict(
            baseline=int(np.sum(advantage > 0)),
            median=np.median(values, axis=0).tolist(),
            margin=[float(advantage.min()), float(advantage.max())],
        )
    return out


def inside(rgb, mask, step, estimates):
    """A narrow dark line inside one region can be a missed seam or a highlight.

    Inspect vertical strips inside the central part of a visible crown.
    The two raw normal estimates must be valid at both flanks. This probe
    never splits a segment or assigns a tooth number.
    """
    if (
        mask.ndim != 2
        or mask.dtype != bool
        or rgb.shape != (*mask.shape, 3)
        or rgb.dtype != np.uint8
        or not 0.03 <= step <= 0.32
        or len(estimates) < 2
    ):
        raise ValueError("Check internal ridge evidence")
    width = round(0.8 / step)
    y, x = np.where(mask)
    if not len(x):
        return None
    h, w = mask.shape
    valid = mask.copy()
    normals = []
    for f in estimates:
        if f.valid.shape != mask.shape or f.normal.shape != (*mask.shape, 3):
            raise ValueError("Incompatible evidence")
        valid &= f.valid
        normals.append(np.degrees(np.arctan2(f.normal[..., 0], f.normal[..., 2])))
    interior = (
        cv2.erode(
            valid.astype("B"),
            np.ones((1, 2 * width + 1), "B"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    rows, cols = np.indices((h, w))
    interior &= (rows > y.min() + 0.04 * np.ptp(y)) & (rows < y.min() + 0.8 * np.ptp(y))
    interior &= (cols >= x.min() + 1.28 / step) & (cols <= x.max() - 1.28 / step)
    eligible = np.flatnonzero(interior.sum(0) * step >= 1.92)
    if not len(eligible):
        return None
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)

    def score(i):
        j = interior[:, i]
        values = 0.5 * (luma[j, i - width] + luma[j, i + width]) - luma[j, i]
        return float(np.mean(np.clip(values, -32, 32)))

    k = max(eligible, key=score)
    j = interior[:, k]
    turns = [float(np.mean(n[j, k - width] - n[j, k + width])) for n in normals]
    if not np.isfinite(turns).all():
        raise ValueError("Invalid normal")
    # Flag strong lines regardless of inferred surface agreement.
    return dict(
        x=int(k),
        y=np.flatnonzero(j).tolist(),
        contrast=score(k),
        turns=turns,
        flag=score(k) >= 8.0,
        both_positive=min(turns) > 0.0,
    )


def assess(results):
    """Can each candidate shift be distinguished anywhere on each side?

    Views without the necessary coverage abstain. A full, clear angle can
    supply evidence for another viewing angle of the *same* action. A
    reversal in any screened comparison always needs inspection.
    """
    if not results:
        raise ValueError("Check comparisons")
    out = {}
    for entry in results.values():
        group = entry["action"] + "_" + entry["view"]
        table = out.setdefault(group, {})
        for shift, reading in entry["summary"]["screened"].items():
            verdict = table.setdefault(shift, dict(clear=[], missing=[], disputed=[]))
            if (
                reading["measured"]
                and min(reading[m]["margin"][0] for m in ("step", "absolute")) <= 0.0
            ):
                tag = "disputed"
            elif not reading["measured"] or reading["measured"] < reading["attempts"]:
                tag = "missing"
            else:
                tag = "clear"
            verdict[tag].append(entry["target"])
    for table in out.values():
        for r in table.values():
            r["status"] = (
                "disputed"
                if r["disputed"]
                else "supported" if r["clear"] else "insufficient"
            )
    return out
