"""Compatibility entry points for the height-only attachment pilot."""
from depth.shell.terminal import circle, projected, recover, supports
import numpy as np


def adapt(
    v, t, images, span, *, start=-1.96, bend=0.041, hull=0.35, blend=0.62, method=None
):
    """Continue the terminal surface to the measured cut without moving its upper support.

    Only height is changed. The transition follows the measured angular
    coordinate, so both sides keep their profile and frontal widths. Bound
    its derivative for upward displacements and verify each proposed motion.
    """
    from dataclasses import replace
    from depth.shell.boundary import loop
    from depth.shell.cuff import estimate
    from depth.shell.safety import safe
    from base import ramp

    if span <= 0.0 or blend <= 0.0:
        raise ValueError("Invalid transition scale")
    old, _ = estimate(images, span, start * span, bend=bend, hull=hull)
    new = replace(old, level=recover(old, images, **(method or {})))
    rim = loop(t, len(v))
    angle = old.phase(v[:, [0, 2]])
    bottom = old.height(angle)
    error = np.max(np.abs(bottom[rim] - v[rim, 1]))
    if error > 0.001 * span:
        raise ValueError(f"Attachment heights do not match starting cut {error}")
    difference = new.height(angle) - bottom
    # No point on or above the top cut can move. A taper wider than the
    # actual extension used to pull the chin down with the terminal contour.
    width = np.minimum(
        old.top - bottom, np.maximum(blend * span, 2.0 * np.maximum(0.0, difference))
    )
    weight = 1.0 - ramp(0.0, 1.0, (v[:, 1] - bottom) / width)
    move = np.zeros_like(v)
    move[:, 1] = weight * difference
    out, safety = safe(v, t, move)
    return out, dict(
        step="opening",
        old=old.level.tolist(),
        new=new.level.tolist(),
        safety=safety,
        peakMm=float(np.max(abs(move[:, 1]))),
        appliedMm=float(np.max(abs(out[:, 1] - v[:, 1]))),
        remainingMm=float(np.max(abs(out[rim, 1] - new.height(angle[rim])))),
    )
