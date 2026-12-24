"""An independent portrait camera anchored to the proportions of the body.

Use the physical scale of the body eyes once. A separate photograph has its own
translation, perspective and looking direction. Never treat it as a digital
zoom into a whole-body frame.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from harness.orbit import Camera, edges_xy, features, rotate
from harness.cranial import landmarks, Framing
from harness.surface import Sensor
from harness.patch import smooth
from base import unit

BEARINGS = {
    "front": (0, 0),
    "left": (90, 0),
    "right": (-90, 0),
    "left45": (45, 0),
    "right45": (-45, 0),
    "high": (0, 25),
    "low": (0, -25),
}


def pupil_scale(sensor, marks, v):
    """Estimate physical IPD in the calibrated, nearly frontal body view."""
    ob, c = sensor.view, sensor.cam
    depth = (v[133] - [0, ob.height * 0.5, 0]) @ rotate(c[None])[0, 2]
    sep = np.linalg.norm(marks[473, :2] - marks[468, :2])
    estimate = sep * ob.pitch * (1 - depth * c[6]) / c[2]
    if not 0.040 < estimate < 0.090:
        raise ValueError(f"Check projected pupil spacing {estimate:g}")
    return float(estimate)


def calibration(name, v, w, ipd, *, profile_guard=True):
    """Robust initialization using the face and skull size, before contour ICP."""
    points = w["points"][:, :2]
    yaw, tilt = BEARINGS[name]
    height = 2.0 * float(v[133, 1])
    centre = 0.5 * (np.asarray(w["rgb"].shape[1::-1]) - 1)
    if name == "front":
        pitch = ipd / np.linalg.norm(points[473] - points[468])
    else:
        crown = np.nonzero(w["foreground"])[0].min()
        chin = points[152, 1]
        pitch = (v[:, 1].max() - v[747, 1]) / (chin - crown)
    if not 0.00008 < pitch < 0.0015:
        raise ValueError(f"Head out of scale {pitch:g}")
    tags = landmarks()
    idx, pts = tags[:, :2].astype(int).T
    target = (points[pts] - centre) * [pitch, -pitch]
    world = v[idx] - [0, height / 2, 0]
    origin = np.array([0.0, 0.0, 1.0, yaw, tilt, 0.0, 0.58])

    def proj(c):
        cam = world @ rotate(c[None])[0].T
        return cam[:, :2] * c[2] / (1 - c[6] * cam[:, 2:]) + c[:2]

    origin[2] = 1.0 - origin[6] * np.median((world @ rotate(origin[None])[0].T)[:, 2])
    origin[:2] = np.median(target - proj(origin), axis=0)
    lat = np.sin(np.deg2rad(yaw))
    far = np.sign(world[:, 0]) * lat < -0.1
    sigma = tags[:, 2] * 0.001 * (1 + lat**2 * (1.1 + far * 8))
    # Limit influence of unreliable jaw landmarks in foreshortened views.
    if abs(yaw) >= 75:
        # Profile trackers place even hidden landmarks on a guessed face.
        # The single visible eye and silhouette carry much more information.
        if profile_guard:
            sigma *= 1.65
        sigma[abs(world[:, 0]) > 0.012] *= 3.0 if profile_guard else 2.0
    prior = [
        0.022,
        0.025,
        0.009 if name == "front" else 0.053,
        2.4 if name == "front" else (3.0 if abs(yaw) >= 75 and profile_guard else 7.0),
        5.8,
        2.4,
        0.21,
    ]

    def residual(c):
        return np.r_[
            (c - origin) / prior, ((proj(c) - target) / sigma[:, None]).ravel()
        ]

    result = least_squares(
        residual,
        origin,
        loss="soft_l1",
        bounds=(
            [-0.3, -0.3, 0.55, -115, -55, -25, 0.06],
            [0.3, 0.3, 1.55, 115, 55, 25, 1.5],
        ),
    )
    if not result.success:
        raise ValueError("Check independent portrait bearing")
    return dict(
        pitch=float(pitch),
        centre=centre.tolist(),
        height=height,
        cam=result.x.tolist(),
        pupil_m=ipd,
    )


class Portrait(Camera):
    def __init__(self, name, record, w):
        self.name = "portrait/" + name
        self.height = record["height"]
        self.mask = w["foreground"]
        self.size = self.mask.shape[::-1]
        self.pitch = record["pitch"]
        self.centre = np.array(record["centre"])
        self.yaw = record["cam"][3]
        self.xy, self.normal = edges_xy(self.mask, self)
        self.tree = cKDTree(features(self.xy, self.normal))


def frame(name, record, w, pivot):
    ob = Portrait(name, record, w)
    z = w["z"]
    n = w["normal"]
    ok = ob.mask & np.isfinite(z) & (n[:, :, 2] > 0.055)
    if not ok.any():
        raise ValueError("Missing portrait depth")
    median = np.median(z[ok])
    ok &= abs(z - median) < 0.65
    if ok.sum() < 0.18 * ob.mask.sum():
        raise ValueError("No portrait depth")
    mass = smooth(ok, 2.5)
    normal = unit(smooth(n * ok[:, :, None], 1.15))
    depth = smooth(np.where(ok, median - z, 0), 2.5) / np.maximum(0.05, mass)
    s = Sensor(
        ob,
        np.array(record["cam"]),
        dict(
            normal=normal, depth=depth, valid=(mass > 0.91), exclude=np.zeros_like(ok)
        ),
    )
    return Framing(s, w["points"], pivot, np.zeros(6))


def bounded_frame(subject, scale, output_size, box, view_size, source_size):
    """Pan the registered sensor if a profile would run off the photograph.

    Work in landmark pixel centres. The native window is in pixel edges.
    Zoom only if a frame of the requested extent cannot fit anywhere.
    """
    rect = np.asarray(box, dtype=float)
    out = np.asarray(output_size, dtype=float)
    source = np.asarray(source_size, dtype=float)
    units = (rect[2:] - rect[:2]) / np.asarray(view_size, dtype=float)
    if (
        min(*out, *source, *units, scale) <= 0
        or not np.isfinite(np.r_[units, out, source, scale, subject]).all()
    ):
        raise ValueError("Check framing dimensions")
    smallest = float(np.min((source - 0.01) / (out * units)))
    actual = min(scale, smallest)
    low = (-rect[:2] + 0.001) / units - 0.5
    high = (source - rect[:2] - 0.001) / units - 0.5
    half = out * actual / 2
    return np.clip(subject, low + half, high - half), actual
