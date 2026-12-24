"""Cross-check a projected lower-arch trajectory against the incisal window."""

import numpy as np
from inspection.incisor_gap import sample
from raster import raster


def take(shot, g):
    return sample(
        g["upper_teeth"].likely, g["lower_teeth"].likely, shot.anchor, shot.plane.step
    )


def score(view, identity, samples, upper, *, width=6.0):
    s, g = view
    if s.split != "fit":
        raise ValueError("Reserved image in pose estimation")
    if s.action != identity:
        raise ValueError("Mixing performances")
    if (
        upper.shape != samples.lower.shape
        or upper.dtype != bool
        or not upper.any()
        or (upper & samples.lower).any()
    ):
        raise ValueError("Check upper arch membership")
    if abs(s.camera.R[2, 0]) > 0.4 or s.profile:
        return dict(reason="oblique", confidence=0.0)
    reading = take(s, g)
    base = reading.report()
    repeat = min(g[k].split_dice for k in ("upper_teeth", "lower_teeth", "opening"))
    raw = dict(observed=base, mirror=float(repeat), confidence=0.0)
    if repeat < 0.58 or reading.width < width:
        return dict(raw, reason="unresolved")
    # Circumscribe likely split error with the two confidence bands. Core
    # and possible masks may overlap at a touching edge. Use as diagnostics.
    for field in ("possible", "core"):
        raw[field] = sample(
            *(getattr(g[k], field) for k in ("upper_teeth", "lower_teeth")),
            s.anchor,
            s.plane.step
        ).report()
    predictions = []
    losses = []
    for p in samples.positions:
        hit, _, _ = raster(
            s.plane.clip(s.camera.project(p)), samples.faces, *s.plane.size
        )
        high = (hit >= 0) & upper[hit]
        low = (hit >= 0) & samples.lower[hit]
        q = sample(high, low, s.anchor, s.plane.step)
        row = q.compare(reading)
        predictions.append(dict(rays=q.report(), match=row))
        # Use the edges of the rigid crowns through a transparent mouth.
        # Missing correspondences cost more than a three-mm residual.
        use = q.valid & reading.valid
        d = np.abs(q.gap[use] - reading.gap[use])
        residual = np.hypot(d, 0.55) - 0.55
        losses.append(
            float(
                (np.minimum(residual, 3.0).sum() + 3.0 * (~use & reading.valid).sum())
                / reading.valid.sum()
            )
        )
    worst = float(min(losses))
    if worst > 2.0 or np.ptp(losses) < 0.28:
        return dict(raw, reason="incompatible", predictions=predictions)
    conf = repeat**2 * min(1.0, reading.width / 12.0) / (1.0 + worst / 0.85)
    return dict(
        raw,
        confidence=float(conf),
        loss=losses,
        best=float(samples.steps[np.argmin(losses)]),
        predictions=predictions,
    )


def estimate(views, samples, upper, area, *, weight=1.0):
    if not views or not 0.0 < weight < 10.0:
        raise ValueError("Check calibration")
    states = {}
    for s, g in views:
        if s.bearing in states:
            raise ValueError("Duplicate view")
        states[s.bearing] = score((s, g), views[0][0].action, samples, upper)
    retained = [r for r in states.values() if r["confidence"]]
    result = dict(views=states, jaw=area["jaw"], used=len(retained), weight=weight)
    if not retained:
        return dict(result, source="arch_only")
    arc = np.asarray(area["steps"])
    if not np.allclose(samples.steps, arc) or set(area["views"]) != set(states):
        raise ValueError("Check sampled articulation")
    rows = [r for r in area["views"].values() if r["confidence"]]
    loss = np.average(
        [r["loss"] for r in retained],
        axis=0,
        weights=[r["confidence"] for r in retained],
    )
    if rows:
        curve = np.average(
            [r["curve"] for r in rows], axis=0, weights=[r["confidence"] for r in rows]
        )
        # Preserve evidence from the area when the gap is ambiguous or barely visible.
        trust = min(1.0, sum(r["confidence"] for r in retained) / 1.20)
        loss = loss * weight * trust + 1.50 * (curve.max() - curve)
    else:
        loss += 0.15 * abs(arc - area["fallback"])
    plausible = arc[loss <= loss.min() + 0.12]
    return dict(
        result,
        jaw=float(arc[loss.argmin()]),
        source="gap",
        loss=loss.tolist(),
        span=[float(plausible.min()), float(plausible.max())],
    )
