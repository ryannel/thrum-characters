"""Cross sections at a common height. Metres in, metres out.

Width is translation invariant. A reference image supplies *apparent* depth
only. Align the centre separately so a posture change cannot force a new spine.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import triangles, ramp

# Fraction of the nominal stature down from the crown.
STATIONS = np.linspace(0.18, 0.62, 221)
BANDS = {
    "chest": (0.216, 0.318, 94),
    "waist": (0.338, 0.405, 10),
    "hips": (0.436, 0.547, 94),
}


def torso_weights(skin, bones):
    """Measure the torso in isolation, regardless of arm swing."""
    arm = np.array(
        [any(k in label for k in ("Arm", "Hand")) for label in bones[: skin.shape[1]]]
    )
    if not arm.any():
        raise ValueError("Check rig names")
    return 1 - np.asarray(skin[:, arm].sum(1)).reshape(-1)


def _edges(vertices, faces, trunk, height, *, axis=2, stations=STATIONS):
    """Intersect all eligible edges, including broad faces between vertex rings."""
    v = np.asarray(vertices)
    f = np.asarray(faces)
    if f.shape[1] == 4:
        f = triangles(f)
    if axis not in (0, 2) or not np.isfinite(v).all() or len(trunk) != len(v):
        raise ValueError("Check mesh")
    y = (height - v[:, 1]) / height
    good = trunk > 0.6
    f = f[good[f].all(1) & (y[f].min(1) <= stations[-1]) & (y[f].max(1) >= stations[0])]
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    low, high = np.minimum(y[a], y[b]), np.maximum(y[a], y[b])
    left = stations.searchsorted(low, "left")
    right = stations.searchsorted(high, "left")
    rows = right - left
    if not rows.any():
        raise ValueError("No sections")
    # Ragged intervals in one vectorized pass, cost proportional to intersections.
    j = np.repeat(np.arange(len(a)), rows)
    i = np.arange(len(j)) + left[j] - (np.cumsum(rows) - rows)[j]
    t = (stations[i] - y[a[j]]) / (y[b[j]] - y[a[j]])
    values = (1 - t) * v[a[j], axis] + t * v[b[j], axis]
    return i, values, t, a[j], b[j]


def sections(vertices, faces, trunk, height, *, axis=2, stations=STATIONS):
    i, values, _, _, _ = _edges(
        vertices, faces, trunk, height, axis=axis, stations=stations
    )
    out = np.full((len(stations), 2), [np.inf, -np.inf])
    np.minimum.at(out[:, 0], i, values)
    np.maximum.at(out[:, 1], i, values)
    if not np.isfinite(out).all():
        raise ValueError("Section gap")
    return out


def distribution(edges, stations=STATIONS):
    if not np.isfinite(edges).all() or edges.shape != (len(stations), 2):
        raise ValueError("Check bounds")
    widths = edges[:, 1] - edges[:, 0]
    return np.array(
        [
            np.percentile(widths[(stations > lo) & (stations < hi)], p)
            for lo, hi, p in BANDS.values()
        ]
    )


def project_profile(mask, height, *, right=True, stations=STATIONS):
    """A strict lateral plate. Retain the intact outer contour in every row."""
    y, x = np.nonzero(mask)
    if (
        not len(x)
        or min(
            x.min(), y.min(), mask.shape[0] - 1 - y.max(), mask.shape[1] - 1 - x.max()
        )
        < 1
    ):
        raise ValueError("Incomplete frame")
    selected = mask if right else mask[:, ::-1]
    units = height / (np.ptp(y) + 1)
    j = np.round(y.min() + np.ptp(y) * stations).astype(int)
    extent = selected[j]
    if not extent.any(1).all():
        raise ValueError("Check contour")
    edges = (
        np.column_stack(
            [extent.argmax(1), selected.shape[1] - extent[:, ::-1].argmax(1)]
        )
        * units
    )
    width = edges[:, 1] - edges[:, 0]
    if width.max() > 0.32 * height or width.min() < 0.045 * height:
        raise ValueError("Check profile or arm intrusion")
    return edges


def section_error(a, b):
    width = lambda x: x[:, 1] - x[:, 0]
    s = (STATIONS >= 0.216) & (STATIONS <= 0.547)
    d = np.abs(width(a) - width(b))[s]
    return dict(
        mean_mm=round(float(d.mean() * 1000), 3),
        p90_mm=round(float(np.percentile(d, 90) * 1000), 3),
    )


class ProfileFit:
    """Optional independent side reference, without using it to fit limb pose.

    Sample the true front and back edges and the derivative of their
    separation. Anatomical controls affect all other silhouettes as usual.
    Camera scales and body pose in the side *photo* are never known.
    """

    def __init__(self, space, photo, strength=1.0):
        self.trunk = torso_weights(space.skin, space.bones)
        self.height = space.height
        self.faces = space.faces
        self.indices = np.arange(20, 181, 4)
        self.stations = STATIONS[self.indices]
        if photo.shape != (len(STATIONS), 2) or not np.isfinite(photo).all():
            raise ValueError("Check reference")
        self.target = gaussian_filter1d(photo[:, 1] - photo[:, 0], 3.7)[self.indices]
        if strength < 0 or not np.isfinite(strength):
            raise ValueError("Check gain")
        # A hanging hand often occludes the front of the upper thigh.
        self.gain = strength * (0.35 + 0.65 * ramp(0.55, 0.46, self.stations))

    def derivatives(self, v):
        i, val, t, a, b = _edges(
            v, self.faces, self.trunk, self.height, stations=self.stations
        )
        ind = np.vstack([np.lexsort((sign * val, i)) for sign in [1, -1]])
        start = np.r_[0, np.flatnonzero(np.diff(i[ind[0]])) + 1]
        if len(start) != len(self.target):
            raise ValueError("Missing section")
        k = ind[:, start]
        return val[k], t[k], a[k], b[k]

    def __call__(self, stance, v):
        z, t, a, b = self.derivatives(v)
        ids, inv = np.unique(np.stack((a, b)), return_inverse=True)
        obs = stance.vertices(ids)
        change = obs - obs[:1]
        lhs, rhs = inv.reshape(2, *a.shape)
        interp = change[:, lhs] * (1 - t[..., None]) + change[:, rhs] * t[..., None]
        # Follow the same horizontal line as vertices move up and down.
        # Near horizontal tangencies are unstable and receive a slope limit.
        d = v[b] - v[a]
        slope = np.clip(d[:, :, 2] / d[:, :, 1], -1.6, 1.6)
        bounds = z + interp[:, :, :, 2] - slope * interp[:, :, :, 1]
        error = bounds[:, 1] - bounds[:, 0] - self.target
        return error * self.gain / (0.014 * np.sqrt(1 + (error[:1] / 0.051) ** 2))
