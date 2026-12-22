"""Blend measured and original plane directions before solving for height."""
import numpy as np


def transfer(previous, measured, confidence, *, linear=False):
    """Interpolate unit vectors in the same camera.

    Weight on the chord is the square root of the mean vertex confidence.
    Squaring it recovers the confidence for a small-angle squared error.
    If directions cancel the proposed update has no defined orientation.
    """
    if (previous.ndim!=2 or previous.shape[1]!=3 or measured.shape!=previous.shape or
            confidence.shape!=(len(previous),) or not np.isfinite(confidence).all() or
            (confidence<0).any() or (confidence>1).any()):
        raise ValueError("Check face directions and confidence")
    def unit(n):
        length = np.linalg.norm(n,axis=1)
        if not np.isfinite(length).all() or (length<1.e-6).any():
            raise ValueError("Unresolved direction")
        return n/length[:,None]
    p,q = unit(previous.astype(float)),unit(measured.astype(float))
    c = confidence if linear else np.sqrt(confidence)
    return unit(p+c[:,None]*(q-p))


def local_edit(before, changed, fitted):
    """Carry the detail edit onto the body only if the two edits are disjoint."""
    if (before.shape!=changed.shape or before.shape!=fitted.shape or
            before.ndim!=2 or before.shape[1]!=3 or
            not all(np.isfinite(x).all() for x in (before,changed,fitted))):
        raise ValueError("Expected three registered coordinate arrays")
    local = np.any(before!=changed,axis=1)
    if np.any(fitted[local]!=before[local]):
        raise ValueError("A local correction overlaps the body fit")
    result = fitted.copy()
    result[local] = changed[local]
    return result,local
