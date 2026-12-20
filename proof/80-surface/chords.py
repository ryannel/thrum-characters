"""Cross-section constraints at the extremities of a projected silhouette.

Matching at equal distance from a measured extreme separates disagreement
about its absolute position from disagreement about the cross-section.
References and calibration remain fixed. Samples vote only along the first
sensor ray, so its x and y coordinates stay unchanged.
"""

import numpy as np
from base import ramp
from depth.section import raster_camera
from depth.shell.outline import constraints
from depth.shell.envelope import row_ends
from transverse import gradient, rays


def sample_chords(mask, side, count):
    """Follow one isolated run. Skip a merger with an unrelated layer."""
    base = np.flatnonzero(mask.any(0))
    if not len(base):
        return None
    x = (base[0] if side == 1 else base[-1]) + side * np.arange(count)
    if np.min(x) < 0 or np.max(x) >= mask.shape[1]:
        return None
    lines = mask[:, x].T
    ends = row_ends(lines)
    lengths = 1 + ends[:, 1] - ends[:, 0]
    holes = lengths - lines.sum(1)
    return x, ends, lengths, holes


def chords(
    model,
    target,
    px,
    side,
    *,
    reach=0.32,
    soft=0.015,
    transverse=1.1,
    taper=0.24,
    offset=0.42,
    discrepancy=0.16,
):
    """Paired endpoints in a common strip. Use the same confidence for both.

    Keep a bounded fraction of the translation as well as the full change
    of thickness. A sharp rise in length signals a new branch. Beyond that
    point we have no reliable correspondence from this extremity.
    """
    count = int(np.ceil(px * reach))
    a = sample_chords(model, side, count)
    b = sample_chords(target, side, count)
    if a is None or b is None or count < 3:
        return
    x, y, height, g = a
    u, w, k, h = b
    if not (0 < x[0] < model.shape[1] - 1 and 0 < u[0] < target.shape[1] - 1):
        return
    good = (
        (height > 0)
        & (k > 0)
        & (y[:, 0] > 0)
        & (w[:, 0] > 0)
        & (w[:, 1] < target.shape[0] - 1)
        & (y[:, 1] < model.shape[0] - 1)
    )
    folded = ramp(soft * px, 0.0, np.maximum(g, h))
    width = ramp(transverse, transverse * 0.55, np.maximum(k, height) / px)
    run = ramp(reach, reach * (1 - taper), np.arange(count) / px)
    jump = np.maximum(abs(np.diff(y, axis=0)), abs(np.diff(w, axis=0))).max(1)
    branch = np.r_[True, np.cumsum(jump > px * discrepancy) == 0]
    valid = folded * run * width * good * branch
    use = valid > 0
    if use.sum() < 3:
        return
    residual = w - y
    bias = np.median(residual[use].mean(1))
    value = residual - (1.0 - offset) * bias
    return x[use], y[use], value[use], valid[use], np.array([u[0] - x[0], bias]) / px


def adjust(
    v,
    t,
    images,
    span,
    *,
    pitch=0.0034,
    radii=(0.103, 0.196, 0.112),
    limit=0.072,
    robust=0.05,
    ridge=0.06,
    angle=10.0,
    **parameters,
):
    ref = images[0].camera
    contributions = []
    report = {}
    for e in images[1:]:
        # Only a sensor that resolves the previously unknown axis can
        # constrain motion. A contour parallel to the ray gives no equation.
        merit = (
            np.abs(e.camera.R[1] @ ref.R[2]) * np.abs(e.camera.R[0] @ ref.R[0])
        ) ** angle
        if merit < 1.0e-3:
            continue
        c, mask, *rest = constraints(e, pitch * span)
        hit, bc, d = raster_camera(
            c, np.float32(c.project(v)), t, *mask.shape[::-1], exterior_only=True
        )
        measured = []
        for side in (-1, 1):
            obs = chords(hit >= 0, mask, span * c.scale, side, **parameters)
            if obs is None:
                continue
            u, ends, value, w, bias = obs
            y = ends.ravel()
            x = u.repeat(2)
            p = c.unproject(np.column_stack([x, y, d[y, x]]))
            axis = rays(ref, p)
            derivative = (c.project(p + span * 0.001 * axis)[:, 1] - y) / (0.001 * span)
            use = np.abs(derivative) > 0.3 * c.scale
            raw = np.divide(value.ravel(), derivative, out=np.zeros(len(y)), where=use)
            mass = merit * e.gain * w.repeat(2) / (span * c.scale)
            mass *= use / np.hypot(1.0, raw / (span * limit))
            amount = span * limit * np.tanh(raw / (span * limit))
            contributions.append((p, amount, mass))
            measured.append(
                dict(
                    x=int(side),
                    count=len(u),
                    offsetMm=(span * bias).tolist(),
                    motionMm=np.percentile(raw, [5, 50, 95]).tolist(),
                )
            )
        report[e.name] = measured
    if not contributions:
        return np.zeros_like(v), report
    return gradient(
        v,
        ref,
        *(np.concatenate(x) for x in zip(*contributions)),
        span,
        radii,
        ridge,
        robust=robust,
    ), report
