"""One global rigid view for each additional input, calibrated before fusion."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from base import unit, ramp
from raster import interp
from .section import raster_camera
from .camera import Camera


def bilinear(a, xy):
    x, y = xy.T
    i, j = x.astype(int).clip(0, a.shape[1] - 2), y.astype(int).clip(0, a.shape[0] - 2)
    u, v = (x - i).clip(0, 1), (y - j).clip(0, 1)
    if a.ndim == 3:
        u = u[:, None]
        v = v[:, None]
    return (a[j, i] * (1 - u) + a[j, i + 1] * u) * (1 - v) + (
        a[j + 1, i] * (1 - u) + a[j + 1, i + 1] * u
    ) * v


def distance(domain):
    mask = np.uint8(domain)
    return cv2.distanceTransform(mask, cv2.DIST_L2, 5) - cv2.distanceTransform(
        1 - mask, cv2.DIST_L2, 5
    )


def anchors(f, q, t, n, cam, shape, step):
    h, w = shape
    down = cam.resample(1.0 / step)
    hit, bar, d = raster_camera(down, down.project(f.unproject(q)), t, w // step, h // step)
    y, x = np.nonzero(hit >= 0)
    pts = down.unproject(np.c_[x, y, d[y, x]])
    directions = (
        unit((interp(n, t, hit[y, x], bar[y, x]) - 127.5) / np.float32([-127.5, 127.5, 127.5]))
        @ f.R
    )
    return pts, directions, hit[y, x]


def align(
    f,
    mesh,
    initial,
    domain,
    observed,
    z,
    span,
    *,
    passes=(0.12, 0.06, 0.025),
    no=0.26,
    range_sigma=0.14,
    boundary=0.06,
    angle=12.0,
    upper=0.19,
    free=0.20,
    peak=0.06,
    prior=1.0,
    debug=False,
):
    if not domain.any() or not np.isfinite(z[domain]).all() or span <= 0:
        raise ValueError("No calibrated range in this view")
    a = initial
    h, w = domain.shape
    scale = initial.scale
    axis = initial.unproject(np.r_[w * 0.5, h * 0.5, initial.offset[2]])
    center = initial.project(axis)
    s = scale * span

    def camera(x):
        R = Rotation.from_rotvec(x[:3], degrees=True).as_matrix() @ initial.R
        pitch = scale * np.exp(x[3])
        off = center + x[4:7] * [s, s, span] - (R @ axis) * [pitch, -pitch, 1.0]
        return Camera(R, pitch, off)

    def blur(a, sigma):
        return cv2.GaussianBlur(np.float32(a), (0, 0), sigma)

    sd = distance(domain) / s
    x = np.zeros(7)
    history = []
    for rad in passes:
        step = max(1, int(s * 0.032))
        pts, n, index = anchors(f, *mesh, a, domain.shape, step)
        sigma = s * rad * 0.6
        norm = unit(blur(observed * domain[:, :, None], sigma))
        mass = blur(domain, sigma)
        mean = blur(np.where(domain, z, 0.0), sigma) / np.maximum(0.001, mass)
        before = a.project(pts)
        rel = n @ a.R[2]
        check = bilinear(sd, before[:, :2])
        dz = (before[:, 2] - bilinear(mean, before[:, :2])) / span
        include = (rel > -0.03) & (check > -0.23) & ((dz > -0.50) | (check < 0.0))
        # Exclude a fixed subset of triangle IDs across all pyramid levels.
        # Sample locations can change as the pose improves. This checks camera
        # residuals within the observation, not generalisation to a new view.
        fit = include & ((index % 7) != 0)
        if fit.sum() < 7 or not np.any(include & ~fit):
            raise ValueError("Insufficient independent overlap to register the next view")
        p0 = pts[fit]
        normal = n[fit]
        facing = ramp(-0.03, 0.22, rel[fit])
        support = ramp(-0.07, 0.04, check[fit])
        consistency = 1 / (1 + (np.abs(dz[fit]) / 0.32) ** 2)
        intensity = (0.12 + 0.88 * facing) * support * consistency
        on = check[fit]

        def terms(par):
            c = camera(par)
            q = c.project(p0)
            uv = q[:, :2]
            depth = bilinear(mean, uv)
            normals = bilinear(norm, uv)
            measured = bilinear(sd, uv)
            d = (q[:, 2] - depth) / span
            tilt = normal @ c.R.T - normals
            comp = [
                (tilt * intensity[:, None] / no).ravel(),
                d * intensity / range_sigma,
                np.minimum(0.0, measured) * (0.25 + 0.75 * consistency) / boundary,
            ]
            if peak:
                tangent = (
                    (1.0 - ramp(0.0, 0.32, rel[fit]))
                    * ramp(-0.2, 0.0, on)
                    * (1.0 - ramp(0.0, 0.13, on))
                )
                comp.append(tangent * measured / peak)
            bounds = np.r_[par[:3] / angle, par[3] / 0.12, par[4:6] / free, par[6] / 0.20]
            comp.append(bounds * prior * np.sqrt(len(p0)) * 0.06)
            return np.concatenate(comp)

        lim = np.r_[[25.0] * 3, upper, 0.46, 0.46, 0.56]
        l, r = -lim, lim
        fit0 = least_squares(
            terms,
            x,
            bounds=(l, r),
            loss="soft_l1",
            f_scale=0.6,
            x_scale="jac",
            max_nfev=32,
            ftol=0.00002,
        )
        x = fit0.x
        a = camera(x)
        hold = include & ~fit

        def stats(cam):
            q = cam.project(pts[hold])
            uv = q[:, :2]
            depth = q[:, 2] - bilinear(mean, uv)
            aligned = n[hold] @ cam.R.T
            score = np.rad2deg(
                np.arccos(np.clip(np.einsum("ij,ij->i", bilinear(norm, uv), aligned), -1.0, 1.0))
            )
            return dict(
                medianAngle=float(np.median(score)),
                medianDepth=float(np.median(abs(depth))),
                outside=int((bilinear(sd, uv) < 0).sum()),
            )

        record = dict(
            sigma=rad,
            fit=len(p0),
            holdout=int(hold.sum()),
            params=x.tolist(),
            before=stats(initial),
            after=stats(a),
        )
        history.append(record)
        if debug:
            print(rad, "fit", len(p0), fit0.nfev, np.round(x, 4), record["before"], record["after"])
    return a, history
