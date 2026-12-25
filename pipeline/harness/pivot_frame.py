"""Camera increments about an anatomical anchor, in physical camera axes.

Pixel focal length and the principal point stay fixed when the camera travels.
The origin for optical depth can change by a constant per exposure. Use depth
differences or eliminate that constant when comparing observations.
"""

import numpy as np
from scipy.spatial.transform import Rotation
from harness.stage import Lens

DEG = np.pi / 180.0


def basis(camera, anchor):
    c = camera
    if (
        np.shape(anchor) != (3,)
        or not np.isfinite(anchor).all()
        or np.shape(c.R) != (3, 3)
        or not np.allclose(c.R @ c.R.T, np.eye(3), atol=2.0e-6)
        or np.linalg.det(c.R) < 0.999
        or not np.isfinite(c.focal)
        or c.focal <= 0
        or not c.inverse >= 0
    ):
        raise ValueError("Check pose and units")
    q = c.project(anchor)
    den = 1.0 - c.inverse * q[2]
    if den <= 0.05 or not np.isfinite(q).all():
        raise ValueError("Anchor behind camera")
    return q[:2], c.focal / den, c.inverse / c.focal


def step(camera, anchor, x):
    """Increment by dx,dy in mm on screen, local rotation in degrees and
    log-scale in percent. Rebase depth to the fixed anchor."""
    if np.shape(x) != (6,) or not np.isfinite(x).all() or abs(x[-1]) > 50.0:
        raise ValueError("Check camera increment")
    uv, unit, inverse = basis(camera, anchor)
    r = Rotation.from_rotvec(x[2:5] * DEG).as_matrix() @ camera.R
    f = unit * np.exp(0.01 * x[-1])
    q = (uv + x[:2] * unit - camera.center) * [1.0, -1.0] / f
    return Lens(camera.size, r, anchor - q @ r[:2], f, camera.center, f * inverse)


def twist(x):
    """For each vector, columns are changes under local x,y,z rotations."""
    return np.cross(np.eye(3)[None], x[:, None, :]).swapaxes(1, 2) * DEG


def differential(camera, anchor, points, normal=None):
    """Jacobians of pixel xy, anchor-relative z, and optionally unit normal."""
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or (
            normal is not None
            and (normal.shape != points.shape or not np.isfinite(normal).all())
        )
    ):
        raise ValueError("Check local samples")
    uv, unit, inverse = basis(camera, anchor)
    p = (points - anchor) @ camera.R.T
    den = 1.0 - unit * inverse * p[:, 2]
    if den.min(initial=1.0) < 0.05:
        raise ValueError("Point behind camera")
    J = camera.differential(points) @ camera.R.T
    d = np.zeros((len(p), 3, 6))
    d[:, 0, 0] = unit / den
    d[:, 1, 1] = unit / den
    spin = twist(p)
    d[:, :2, 2:5] = J @ spin
    d[:, 2, 2:5] = spin[:, 2]
    d[:, :2, 5] = 0.01 * np.sum(J * p[:, None, :], axis=2)
    if normal is None:
        return d
    n = np.zeros_like(d)
    n[:, :, 2:5] = twist(normal @ camera.R.T)
    return d, n


def assume(camera, anchor, *, centered=True, focal_px=None):
    """Test different internal camera parameters. Preserve the pivot's
    screen position, pixel scale in its plane, and the camera orientation.
    """
    uv, f, i = basis(camera, anchor)
    if focal_px is not None:
        if (
            not np.isfinite(focal_px)
            or not 1.1 * camera.size[0] < focal_px < 100.0 * camera.size[0]
        ):
            raise ValueError("Check pixel focal length")
        i = 1.0 / focal_px
    c = (np.asarray(camera.size) - 1.0) * 0.5 if centered else camera.center
    offset = (uv - c) * [1.0, -1.0] / f
    return Lens(camera.size, camera.R, anchor - offset @ camera.R[:2], f, c, f * i)
