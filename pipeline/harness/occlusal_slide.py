"""An opening arc between otherwise rigid endpoints of a jaw excursion."""

import numpy as np
from scipy.spatial.transform import Rotation


def bell(t):
    if not np.all(np.isfinite(t)) or np.any((np.asarray(t) < 0) | (np.asarray(t) > 1)):
        raise ValueError("Outside calibrated travel")
    return 4.0 * t * (1.0 - t)


def jaw(v, weight, axis, angle, pivot, travel):
    """Apply just the opening component in the skull coordinate frame."""
    if abs(np.linalg.norm(axis) - 1.0) > 1.0e-5 or not np.isfinite(weight):
        raise ValueError("Invalid rotation")
    R = Rotation.from_rotvec(axis * angle * weight).as_matrix()
    return (v - pivot) @ R.T + pivot + travel * weight


def choose_arc(check, steps=24):
    """Smallest sampled arc clearing the tested path, padded and rechecked."""
    if steps < 4:
        raise ValueError("Need intermediate samples")
    ts = np.arange(1, steps, dtype=float) / steps
    if not (check(0.0, 0.0) and check(1.0, 0.0)):
        raise ValueError("Repair the endpoints first")
    failed = [t for t in ts if not check(t, 0.0)]
    if not failed:
        return 0.0, []
    for gain in (0.004, 0.008, 0.016, 0.024, 0.036, 0.054, 0.081, 0.12):
        if not all(check(t, gain * bell(t)) for t in failed):
            continue
        for a in (gain * 1.14, gain):
            if all(check(t, a * bell(t)) for t in ts):
                return a, list(map(float, failed))
    raise ValueError("No unobstructed slide in the permitted range")
