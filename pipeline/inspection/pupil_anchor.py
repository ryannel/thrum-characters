"""An independent image cue for checking projection and lid coverage.

Start near a detector window. Locate a compact, dark interior with local
contrast under multiple thresholds. No mesh estimate or candidate camera
enters that measurement. This is a review probe, not a gaze solver.
"""

import cv2
import numpy as np


def probe(rgb, step):
    if (
        rgb.ndim != 3
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
        or not 0.03 <= step <= 0.25
        or min(rgb.shape[:2]) * step < 14
    ):
        raise ValueError("Check reference eye crop")
    z = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    z = cv2.GaussianBlur(z, (0, 0), 0.095 / step)
    y, x = np.indices(z.shape)
    center = (np.array(z.shape[::-1]) - 1.0) * 0.5
    box = (np.abs(y - center[1]) < 6 / step) & (np.abs(x - center[0]) < 8 / step)
    lo, hi = np.percentile(z[box], [0.7, 65])
    kernel = 2 * round(0.91 / step) + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    rows = []
    for ratio in (0.11, 0.18, 0.25):
        level = lo + ratio * (hi - lo)
        n, ids, stat, xy = cv2.connectedComponentsWithStats((z < level).astype("B"))
        candidates = []
        for j in range(1, n):
            distance = np.linalg.norm((xy[j] - center) * step)
            area = stat[j, 4] * step**2
            w, h = stat[j, 2:4] * step
            if (
                distance > 6.8
                or min(w, h) < 0.65
                or max(w, h) > 5.0
                or not 1 <= area <= 14
                or area < 0.42 * w * h
            ):
                continue
            v = ids == j
            outer = (~v) & (cv2.dilate(v.astype("B"), disk) > 0)
            contrast = z[outer].mean() - z[v].mean()
            if contrast < 16:
                continue
            penalty = distance + 0.3 * abs(7.0 - area) + 16 / contrast
            candidates.append(
                dict(
                    penalty=float(penalty),
                    xy=xy[j].tolist(),
                    area=float(area),
                    width=float(w),
                    height=float(h),
                    contrast=float(contrast),
                )
            )
        candidates.sort(key=lambda t: t["penalty"])
        rows.append(dict(level=float(level), candidates=candidates))
    hits = [r["candidates"][0] for r in rows if r["candidates"]]
    info = dict(trials=rows, n=len(hits))
    if len(hits) < 2:
        return dict(info, status="insufficient")
    points = np.array([v["xy"] for v in hits])
    spread = float(
        np.max(np.linalg.norm(points[:, None] - points[None], axis=-1)) * step
    )
    if spread > 0.55:
        return dict(info, status="unstable", spread=spread)
    # Competing dark features that recur under multiple thresholds are ambiguous.
    center = np.median(points, axis=0)
    rivals = [
        np.array(
            [
                p["xy"]
                for p in r["candidates"][1:]
                if np.linalg.norm(np.array(p["xy"]) - center) * step > 1.5
            ]
        ).reshape(-1, 2)
        for r in rows
    ]
    if any(
        (np.linalg.norm(a[:, None] - b, axis=-1) * step < 0.55).any()
        for j, a in enumerate(rivals)
        for b in rivals[:j]
    ):
        return dict(info, status="competing", spread=spread)
    return dict(
        info,
        status="supported",
        spread=spread,
        xy=center.tolist(),
        area=float(np.median([r["area"] for r in hits])),
    )


def compare(probe, part, globe, step):
    """What can and cannot be seen along the measured rays?

    Missing visible pupils have no centre error. Record absence separately
    instead of awarding a small residual or inventing a sentinel distance.
    """
    if (
        globe.dtype != bool
        or globe.ndim != 2
        or globe.shape != part.shape
        or not 0.03 <= step <= 0.25
    ):
        raise ValueError("Check render")
    eye = (part >= 2) & (part <= 4)
    if (eye & ~globe).any():
        raise ValueError("Inconsistent occlusion")
    pupil = part == 4
    info = dict(
        eye_mm2=float(eye.sum() * step**2), pupil_mm2=float(pupil.sum() * step**2)
    )
    if probe["status"] != "supported":
        return dict(info, status="insufficient")
    xy = np.asarray(probe["xy"])
    if (
        xy.shape != (2,)
        or not np.isfinite(xy).all()
        or np.any(xy < 0)
        or np.any(xy >= globe.shape[::-1])
    ):
        raise ValueError("Invalid measured pupil")

    def distance(mask):
        if not mask.any():
            return None
        a = np.column_stack(np.where(mask))[:, ::-1]
        return float(np.linalg.norm(a - xy, axis=1).min() * step)

    info.update(
        to_globe=distance(globe), to_eye=distance(eye), to_pupil=distance(pupil)
    )
    if info["pupil_mm2"] < 0.08:
        return dict(info, status="hidden")
    center = np.column_stack(np.where(pupil))[:, ::-1].mean(0)
    delta = (center - xy) * step
    return dict(
        info,
        status="visible",
        xy=center.tolist(),
        delta=delta.tolist(),
        error=float(np.linalg.norm(delta)),
    )
