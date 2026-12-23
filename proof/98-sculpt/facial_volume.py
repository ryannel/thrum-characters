"""Audit generated cranial shape as a local depth observation of E's own face."""

from target import HOME, digest, write
from details import points
from likeness import reload
from prior import generated
from harness.orbit import rotate
from harness.cranial import landmarks
from studio import save, image, buffer, board, render
from base import ramp
from raster import sample
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import cv2, time


def coarse(v, f):
    centre = 0.5 * (v.min(0) + v.max(0))
    scale = 860.0 / np.ptp(v, axis=0).max()
    # Canonical registration uses the well-supported anterior surface.
    arr = (v - centre) * scale
    buf = buffer(arr, f, [0, 0, 0], span=960, size=(960, 960), yaw=0, pitch=0)
    im = image(buf, light=-32, up=20)
    p = points(im)
    if len(p) < 478:
        raise ValueError("No landmark detection on generated shape")
    # A single missing voxel can expose the whole back wall to a nose landmark.
    z = cv2.medianBlur(buf[2].astype("f"), 5)
    cloud = np.column_stack([p[:, 0] - 479.5, -p[:, 1] + 479.5, sample(z, p[:, :2])])
    return arr, p, cloud, im


def register(vertices, faces, ref, framing):
    m, marks, cloud, clay = coarse(vertices, faces)
    tags = landmarks()
    s, offset = framing.fitted()
    ob, c = s.view, s.cam
    R = rotate(c[None])[0]
    middle = np.array([0.0, ob.height / 2, 0.0]) - offset
    world = (ref - middle) @ R.T
    i, j = tags[:, :2].astype(int).T
    # The source and predicted depth readings of the visible features.
    ok = (abs(cloud[j, 2]) < 500) & (tags[:, 2] < 4.5)
    X, Y = i[ok], j[ok]
    a = cloud[Y]
    b = ob.metric(framing.marks[Y, :2])
    est = np.linalg.norm(b - b.mean(0)) / np.linalg.norm(a[:, :2] - a[:, :2].mean(0))
    zb = np.median(world[X, 2] - a[:, 2] * est)
    xy = np.median(b * (1 - c[6] * world[X, 2:3]) / c[2] - a[:, :2] * est, axis=0)
    anchor = np.r_[xy, zb]

    def camera(p, x):
        return (
            p @ (Rotation.from_rotvec(x[:3]).as_matrix().T) * (est * np.exp(x[3]))
            + anchor
            + x[4:]
        )

    def residual(x):
        est3 = camera(a, x)
        pixels = est3[:, :2] * c[2] / (1.0 - c[6] * est3[:, 2:3])
        return np.r_[
            x[:4] / [0.066, 0.052, 0.025, 0.048],
            x[4:] / 0.025,
            ((pixels - b) / 0.0019).ravel(),
            (est3[:, 2] - world[X, 2]) / 0.006,
        ]

    result = least_squares(residual, np.zeros(7), loss="soft_l1")
    body = camera(m, result.x) @ R + middle
    fit = camera(a, result.x)
    reg = fit[:, :2] * c[2] / (1.0 - c[6] * fit[:, 2:3])
    rms = np.linalg.norm(reg - b, axis=1) * 1.0e3
    return (
        body,
        clay,
        dict(
            fit=result.x.tolist(),
            projection_mm=np.percentile(rms, [50, 90, 100]).round(3).tolist(),
            anchor_ids=X.tolist(),
            depth_difference_mm=((fit[:, 2] - world[X, 2]) * 1.0e3).round(2).tolist(),
        ),
    )


def run():
    t = time.monotonic()
    out = HOME / "lenses"
    src = np.load(out / "initial.npz")
    ref = src["v"]
    cams = reload(ref, out)
    s = cams["front"]
    raw, f = generated("head")
    body, clay, info = register(raw, f, ref, s)
    print(info, flush=True)
    save(clay, out / "generated.jpg")
    cam, corr = s.fitted()
    hit, b, z = cam.view.raster(body + corr, f, cam.cam)
    valid = hit >= 0
    z = cv2.medianBlur(z, 5)
    # A robust Gaussian average of nearby visible samples only.
    support = cv2.GaussianBlur(valid.astype("f"), (0, 0), 2.6)
    d = cv2.GaussianBlur(np.where(valid, z, 0), (0, 0), 2.6) / np.maximum(0.05, support)
    trust = valid * (support > 0.97) * ramp(0.006, 0.001, abs(d - z))
    z = cv2.GaussianBlur(np.where(valid, z, 0) * trust, (0, 0), 2.6) / np.maximum(
        0.04, cv2.GaussianBlur(trust, (0, 0), 2.6)
    )
    validity = cv2.GaussianBlur(trust, (0, 0), 2.6) > 0.86
    np.savez(out / "prior.npz", depth=z, valid=validity)
    p = np.array([0, 1586, 47])
    save(
        board(
            [
                [
                    render(body * 1000, f, p, span=300, size=(474, 548), yaw=y, pitch=2)
                    for y in [0, -38, -82, 139]
                ]
            ]
        ),
        out / "prior.jpg",
        1450,
    )
    info.update(
        source=digest(out / "initial.npz"),
        cache=digest(out / "prior.npz"),
        seconds=round(time.monotonic() - t, 2),
    )
    write(out / "prior.json", info)
    print("seconds", info["seconds"], flush=True)


if __name__ == "__main__":
    run()
