"""Sample a deforming surface without baking rigid parts into soft targets."""

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Track:
    """Absolute poses of one joint, expressed in the parent's rigid frame."""

    xyz: np.ndarray
    xyzw: np.ndarray
    peak: np.ndarray


def rigid(p, poses, pivot, parent, *, limit=0.002):
    """Fit proper rotations in mm. Never approximate a non-rigid part silently."""
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or len(p) < 4
        or poses.ndim != 3
        or not len(poses)
        or poses.shape[1:] != p.shape
        or pivot.shape != (3,)
        or parent.shape != (3,)
        or not np.isfinite(poses).all()
        or not np.isfinite(p).all()
        or not np.isfinite(pivot + parent).all()
        or not 0 < limit <= 1
    ):
        raise ValueError("Check rigid measurements")
    flat = p - p.mean(0)
    mean = poses.mean(1)
    u, s, vt = np.linalg.svd(flat.T @ (poses - mean[:, None]))
    if np.any(s[:, 1] < 1.0e-7 * s[:, 0]) or np.any(s[:, 1] <= 0.0):
        raise ValueError("Need a defined rotation axis")
    u[:, :, 2] *= np.linalg.det(u @ vt)[:, None]
    rt = u @ vt
    xyz = (pivot - p.mean(0)) @ rt + mean - parent
    peak = np.linalg.norm(flat @ rt + mean[:, None] - poses, axis=-1).max(1)
    if peak.max() > limit:
        raise ValueError(f"Rigid error {peak.max():.6f} mm exceeds {limit}")
    quat = Rotation.from_matrix(rt.transpose(0, 2, 1)).as_quat()
    # Keep neighbouring dot products positive, also when a rotation crosses pi.
    signs = np.where(np.sum(quat[:-1] * quat[1:], 1) < 0, -1.0, 1.0)
    quat[1:] *= np.cumprod(signs)[:, None]
    return Track(xyz, quat, peak)


def keys(samples, step, soft, unsafe, *, tolerance=None):
    """Preserve every original sample. Subdivide only on demonstrated need.

    The motion tolerance is measured only on available intermediate soft
    samples. The contact callback tests the whole segment, including where
    no instantaneous pose happens to show a hit. Return a decision ledger.
    """
    if (
        samples.ndim != 3
        or not samples.shape[1]
        or samples.shape[-1] != 3
        or not isinstance(step, int)
        or step <= 0
        or step & (step - 1)
        or len(samples) < step + 1
        or (len(samples) - 1) % step
        or soft.dtype != bool
        or soft.shape != (samples.shape[1],)
        or not soft.any()
        or (tolerance is not None and not 0 < tolerance <= 100.0)
        or not np.isfinite(samples).all()
    ):
        raise ValueError("Check samples, step or tolerance")
    selected = [0]
    log = []

    def segment(i, j):
        hits = unsafe(i, j)
        peak = 0.0
        if tolerance is not None and j - i > 1:
            a, b = samples[i, soft], samples[j, soft]
            for k in range(i + 1, j):
                q = a + (b - a) * ((k - i) / (j - i))
                peak = max(
                    peak, float(np.linalg.norm(samples[k, soft] - q, axis=-1).max())
                )
        if hits or (tolerance is not None and peak > tolerance):
            if j - i < 2:
                raise ValueError(f"Unresolved segment {i} to {j}: {hits}")
            m = (i + j) // 2
            log.append(dict(start=i, end=j, split=m, contact=hits, deviation=peak))
            segment(i, m)
            segment(m, j)
        else:
            selected.append(j)

    for i in range(0, len(samples) - 1, step):
        segment(i, i + step)
    return np.array(selected), log


def one_hot(basis, deltas):
    """Drop exactly repeated keys without changing any intermediate weights."""
    if (
        basis.ndim != 2
        or basis.shape[1] != 3
        or deltas.ndim != 3
        or not len(deltas)
        or not len(basis)
        or deltas.shape[1:] != basis.shape
        or not np.isfinite(basis).all()
        or not np.isfinite(deltas).all()
    ):
        raise ValueError("Check morph samples")
    lookup = {}
    first = []
    record = []
    for i, d in enumerate(deltas):
        if not d.any():
            record.append(-1)
            continue
        key = d.tobytes()
        if key not in lookup:
            lookup[key] = len(first)
            first.append(i)
        record.append(lookup[key])
    w = np.zeros((len(deltas), len(first)), dtype=np.float32)
    rows = np.flatnonzero(np.asarray(record) >= 0)
    w[rows, np.asarray(record)[rows]] = 1.0
    return np.array(first, dtype=int), w
