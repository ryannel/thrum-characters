"""Move a previously cut trial to the measured opening for comparison."""
import numpy as np
from depth.shell.terminal import circle, find_radius, fit_contours, horizontal, widths


def motion(v, rim, old, new, *, strength=1.0):
    """Change only the extension below the cut. Angle is invariant."""
    from base import ramp

    span = old.span
    angle = old.phase(v[:, [0, 2]])
    bottom = old.height(angle)
    error = np.max(np.abs(bottom[rim] - v[rim, 1]))
    if error > 0.001 * span:
        raise ValueError(f"Attachment heights do not match starting cut {error}")
    x = v[:, [0, 2]] - old.center
    r = np.linalg.norm(x, axis=1)
    shift = np.zeros_like(v)
    # Estimate the current radial function from actual boundary positions.
    # Avoid arbitrary vertex density weights on a clipped triangulation.
    theta = np.arange(360) * np.pi / 180.0
    ix = np.argsort(angle[rim])
    radius = np.interp(theta, angle[rim][ix], r[rim][ix], period=2 * np.pi)
    from scipy.ndimage import gaussian_filter1d

    fitted = gaussian_filter1d(radius, 3.0, mode="wrap")
    target = np.linalg.norm(new.coordinates(circle(theta))[0] - old.center, axis=1)
    fraction = (target / fitted - 1.0) * strength
    ratio = np.interp(angle, theta, fraction, period=2 * np.pi)
    s = np.maximum(0.0, np.minimum(1.0, (old.top - v[:, 1]) / (old.top - bottom)))
    # Use a monotone blend even if the opening is to be raised.
    h = new.height(angle)
    w = np.minimum(1.0, (old.top - h) / np.maximum(0.001 * span, h - bottom))
    blend = (1.0 - w) * s + w * ramp(0.0, 1.0, s)
    shift[:, 1] = (h - bottom) * blend
    shift[:, [0, 2]] = x * (ratio * ramp(0.0, 1.0, s))[:, None]
    return shift


def adapt(
    v, t, images, span, *, start=-1.96, bend=0.041, hull=0.35, strength=1.0, **settings
):
    from depth.shell.boundary import loop
    from depth.shell.cuff import estimate
    from depth.shell.safety import safe

    old, _ = estimate(images, span, start * span, bend=bend, hull=hull)
    new = fit_contours(old, images, **settings)
    rim = loop(t, len(v))
    move = motion(v, rim, old, new, strength=strength)
    out, safety = safe(v, t, move)
    if np.any(v[v[:, 1] >= old.top] != out[v[:, 1] >= old.top]):
        raise ValueError("Movement above the cut")
    return out, dict(
        step="opening",
        old=old.level.tolist(),
        new=new.level.tolist(),
        radii=new.radial.tolist(),
        safety=safety,
        peakMm=float(np.max(abs(move))),
        remainingMm=float(
            np.max(abs(out[rim, 1] - new.height(new.phase(out[rim][:, [0, 2]]))))
        ),
    )
