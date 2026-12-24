"""Audit paired photographs before deriving any pose or shape.

All units are native pixels. A similarity is a *hypothesis* about a repeated
view. Check spatial support, a set of independent matches, and registration
sensitivity at the requested site. Neither sparse flow nor a resampled
confidence band proves rigidity of the subject.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from harness.stage import apply, invert


def through_fixed(source_to_fixed, destination_to_fixed):
    """Map source pixels to destination when both maps lead to the same image.

    Example: AA -> smile and neutral -> smile give AA -> neutral. A
    neutral-to-AA inverse used on the wrong side can appear plausible
    near the centre, especially when both rotations are small.
    """
    for matrix in (source_to_fixed, destination_to_fixed):
        if (
            np.shape(matrix) != (2, 3)
            or not np.isfinite(matrix).all()
            or np.linalg.det(np.asarray(matrix)[:, :2]) <= 1.0e-8
        ):
            raise ValueError("Check registration maps to common frame")
    return invert(np.asarray(destination_to_fixed, float)) @ np.vstack(
        [source_to_fixed, [0.0, 0.0, 1.0]]
    )


@dataclass(frozen=True)
class Features:
    xy: np.ndarray
    desc: np.ndarray

    def __post_init__(self):
        if (
            self.xy.shape != (len(self.desc), 2)
            or self.desc.shape != (len(self.xy), 128)
            or self.desc.dtype != np.float32
            or not np.isfinite(self.desc).all()
            or not np.isfinite(self.xy).all()
        ):
            raise ValueError("Check feature cache")

    @classmethod
    def measure(cls, rgb):
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Use original RGB8")
        a = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        b = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(16, 18)).apply(a)
        key, d = cv2.SIFT_create(
            nfeatures=7600, contrastThreshold=0.015, edgeThreshold=12
        ).detectAndCompute(b, None)
        if d is None or not len(key):
            return cls(np.empty((0, 2)), np.empty((0, 128), np.float32))
        return cls(
            np.array([v.pt for v in key]),
            np.sqrt(d / np.maximum(np.sum(d, axis=1, keepdims=True), 0.001)),
        )

    def mutual(self, other, ratio=0.77):
        if not 0 < ratio < 1:
            raise ValueError("Check ratio")
        if min(len(self.desc), len(other.desc)) < 2:
            return self.xy[:0], other.xy[:0]

        def good(s, t):
            return {
                i.queryIdx: i.trainIdx
                for i, j in cv2.BFMatcher().knnMatch(s, t, k=2)
                if i.distance < ratio * j.distance
            }

        ab = good(self.desc, other.desc)
        ba = good(other.desc, self.desc)
        pairs = np.array(
            [(i, j) for i, j in ab.items() if ba.get(j) == i], int
        ).reshape(-1, 2)
        return self.xy[pairs[:, 0]], other.xy[pairs[:, 1]]


def estimate(p, q):
    # Complex multiplication gives the least-squares rotation and uniform
    # scale taking live q back to reference p without shear or reflection.
    a, b = p.mean(0), q.mean(0)
    x, y = (q - b).T
    u, v = (p - a).T
    d = float(x @ x + y @ y)
    if d < 1.0e-6:
        raise ValueError("No baseline")
    c = (x @ u + y @ v) / d
    s = (x @ v - y @ u) / d
    mat = np.array([[c, -s], [s, c]])
    return np.column_stack([mat, a - mat @ b])


def alignment(ref, live, site, *, cut=3.0, min_span=120.0, min_count=12):
    """Diagnose one pair inside previously chosen static source regions.

    Reserve every fourth distinct location (spatially ordered) before RANSAC.
    Extrapolation checks use the inlier locations, never the tracked feature.
    This measures repeatability, not the effects of nonrigid local movement.
    """
    if (
        ref.ndim != 2
        or ref.shape[1] != 2
        or live.shape != ref.shape
        or np.shape(site) != (2,)
        or not np.isfinite(ref).all()
        or not np.isfinite(live).all()
        or not np.isfinite(site).all()
        or not 0.1 <= cut <= 40
        or not 1 <= min_span
        or min_count < 6
    ):
        raise ValueError("Check registration input")
    # Duplicated scale/orientation descriptors at one XY are one witness.
    _, ix = np.unique(np.rint(ref / 3).astype(int), axis=0, return_index=True)
    p = ref[ix]
    q = live[ix]
    info = dict(candidates=len(ref), distinct=len(p), reliable=False)
    test = np.arange(len(p)) % 4 == 0
    if sum(~test) < min_count:
        return dict(info, reason="few matches")
    M, _ = cv2.estimateAffinePartial2D(
        q[~test],
        p[~test],
        ransacReprojThreshold=cut,
        confidence=0.999,
        refineIters=25,
        maxIters=2500,
    )
    if M is None:
        return dict(info, reason="no similarity")
    err = np.linalg.norm(apply(M, q) - p, axis=1)
    fit = (err < cut) & ~test
    if fit.sum() < min_count:
        return dict(info, reason="weak consensus", inliers=int(fit.sum()))
    M = estimate(p[fit], q[fit])
    dist = np.linalg.norm(apply(M, q) - p, axis=1)
    hold = (dist < cut) & test
    spread = np.ptp(p[fit], axis=0)
    info.update(
        matrix=M.tolist(),
        inliers=int(fit.sum()),
        tested=int(test.sum()),
        held_inliers=int(hold.sum()),
        held_radius_px=float(np.percentile(dist[test], 50)),
        similarity_scale=float(np.linalg.norm(M[0, :2])),
        angle_deg=float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))),
        span_px=spread.tolist(),
        median_fit_px=float(np.median(dist[fit])),
    )
    if min(spread) < min_span or hold.sum() < max(3, test.sum() * 0.18):
        return dict(info, reason="narrow or unconfirmed")
    anchor = apply(M, np.asarray(site))
    groups = []
    for a in range(2):
        for side in (-1, 1):
            use = fit & (side * (p[:, a] - np.median(p[fit, a])) >= 0)
            if use.sum() < 5 or np.linalg.norm(np.ptp(p[use], axis=0)) < min_span:
                continue
            alt = estimate(p[use], q[use])
            groups.append(apply(alt, np.asarray(site)) - anchor)
    if len(groups) < 3:
        return dict(info, reason="no split support")
    delta = np.max(abs(np.stack(groups)), axis=0)
    info.update(
        held_median_inlier_px=float(np.median(dist[hold])),
        transfer_shift_px=(anchor - site).tolist(),
        split_site_px=delta.tolist(),
        translation_only_px=np.median(p[fit] - q[fit], axis=0).tolist(),
    )
    if (
        not 0.85 <= info["similarity_scale"] <= 1.18
        or abs(info["angle_deg"]) > 8
        or max(delta) > 3 * cut
    ):
        return dict(info, reason="pose or leverage")
    return dict(info, reliable=True)


def fixed_band(rgb, center, pitch, width_mm=2.8):
    """Sharpest sustained light-to-dark edge at fixed lateral sites.

    No mask, template or pose key enters. The output is a *candidate* edge.
    Inspect its material, occlusion and competing peaks before interpreting
    the measurement. Caller supplies an already registered upper-lip crop.
    """
    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
        or not 0.02 <= pitch <= 0.6
        or not 1.0 <= width_mm <= 4
        or np.shape(center) != (2,)
        or not np.isfinite(center).all()
    ):
        raise ValueError("Check original plate and pixel scale")
    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    smooth = max(0.8, 0.17 / pitch)
    grad = -gaussian_filter1d(v, smooth, order=1, axis=0)
    rows = []
    for side in (-1, 1):
        cx = int(round(center[0] + side * 3.9 / pitch))
        h = int(round(width_mm * 0.5 / pitch))
        if cx - h < 0 or cx + h >= rgb.shape[1]:
            raise ValueError("Band outside plate")
        dx = slice(cx - h, cx + h + 1)
        strength = np.median(grad[:, dx], 1)
        i = int(np.argmax(strength))
        peak = float(strength[i])
        margin = max(2, int(round(0.85 / pitch)))
        if min(i, len(strength) - 1 - i) < margin or peak < 6.0:
            rows.append(dict(x=cx, edge=None, reason="weak edge"))
            continue
        other = np.max(strength[np.abs(np.arange(len(v)) - i) >= margin])
        contrast = peak / max(1.0, float(other))
        a, b, c = strength[i - 1 : i + 2]
        y = float(i + 0.5 * (c - a) / max(1e-8, 2 * b - a - c))
        local = np.argmax(grad[:, dx], axis=0)
        agree = float(np.mean(abs(local - y) <= max(2, 0.45 / pitch)))
        rows.append(
            dict(
                x=cx,
                edge=y,
                half=h,
                gradient=peak,
                margin=contrast,
                consensus=agree,
                reliable=bool(contrast >= 1.8 and agree >= 0.70),
            )
        )
    return rows


def edge_difference(base, other, registration, pitch, limit_mm=0.6):
    """Require both columns and stable registration checks, or abstain.

    This is a review threshold. A conspicuous light edge can be the wrong
    material. Always retain both original images and the bands in the report.
    """
    if not 0.02 <= pitch <= 0.6 or not 0 < limit_mm < 10:
        raise ValueError("Check limits")
    if not registration.get("reliable"):
        return dict(status="weak", reason="registration")

    def score(row):
        if len(row) != 2 or not all(j.get("reliable") for j in row):
            return None
        return np.array([j["edge"] for j in row], float)

    a, b = score(other["hits"]), score(base["hits"])
    if a is None or b is None:
        return dict(status="weak", reason="edge")
    if base["origin"] != other["origin"]:
        raise ValueError("Changed crop")
    delta = a - b
    sensitivity = {}
    for k, raw in other["repeat"].items():
        c = score(raw)
        d = score(base["repeat"].get(k, base["hits"]))
        sensitivity[k] = None if c is None or d is None else float(np.mean(c - d))
    check = {"translation", "width1.8", "width3.8"}
    limit = max(limit_mm / pitch, 2.0 * registration["split_site_px"][1], 2.0)
    data = dict(
        delta_px=float(np.mean(delta)),
        columns_px=delta.tolist(),
        sensitivity=sensitivity,
        limit_px=limit,
    )
    if any(sensitivity.get(k) is None for k in check):
        return dict(data, status="weak", reason="sensitivity")
    v = np.r_[delta, [sensitivity[k] for k in sorted(check)]]
    if v.min() > limit or v.max() < -limit:
        return dict(data, status="drift")
    if (
        np.max(abs(v)) <= max(2.0, limit_mm / pitch)
        and registration["split_site_px"][1] <= limit_mm / pitch
    ):
        return dict(data, status="within")
    return dict(data, status="weak", reason="unstable")
