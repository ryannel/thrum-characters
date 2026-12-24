"""Visible orbital anatomy from exact triangle ancestry on a reopened asset.

The lining continues behind the lid. A ray reaching several rings inside
the pocket diagnoses a different problem from a visible wet margin.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from inspection.projection import draw
from inspection.plane import Plane
from harness.stage import Lens

# 1–9 inner face bands from the rim backwards, 10–12 dry lid, 13 exterior,
# 14 sclera, 15 iris, 16 pupil, 17 other. Zero is background.
PALETTE = np.uint8(
    [
        [3, 5, 8],
        [255, 247, 146],
        [251, 203, 100],
        [228, 147, 58],
        [215, 75, 31],
        [200, 50, 53],
        [166, 35, 39],
        [130, 18, 42],
        [90, 13, 34],
        [48, 4, 22],
        [131, 106, 209],
        [100, 91, 157],
        [77, 65, 123],
        [64, 75, 90],
        [83, 179, 161],
        [68, 129, 117],
        [27, 58, 66],
        [189, 128, 100],
    ]
)


def classify(quads, rows, back, part, parent):
    if (
        not np.array_equal(rows[0], back[0])
        or rows.ndim != 2
        or back.ndim != 2
        or len(back) < 4
        or len(rows) < 4
        or len(np.unique(np.vstack([rows, back[1:]]))) != rows.size + back[1:].size
        or part.shape != parent.shape
    ):
        raise ValueError("Check orbital rings")
    code = np.zeros(len(part), "u1")
    skin = part == 0
    if np.any(parent[skin] < 0) or np.any(parent[skin] >= len(quads)):
        raise ValueError("Lost lid ancestry")
    Q = quads[parent[skin]]
    coords = np.full(int(quads.max()) + 1, 19.0)
    coords[back] = -np.arange(len(back))[:, None]
    coords[rows] = np.arange(len(rows))[:, None]
    u = coords[Q].mean(1)
    code[skin] = np.where(
        u < 0,
        1 + np.floor(-u).astype(int).clip(0, 8),
        np.where(u < 3, 10 + np.floor(u).astype(int), 13),
    )
    code[~skin] = np.where(part[~skin] < 4, 13 + part[~skin], 17)
    return code


def trace(p, t, code, origin, R, pixels=394, span=42.0):
    if (
        span <= 0
        or not np.isfinite(span)
        or pixels < 64
        or pixels > 1600
        or not np.allclose(R.T @ R, np.eye(3), atol=1.0e-5)
        or np.linalg.det(R) <= 0.0
    ):
        raise ValueError("Check macro lens")
    step = span / pixels
    size = (pixels, round(pixels * 0.64))
    cam = Lens(np.array(size), R, origin, 1.0 / step, (np.array(size) - 1) * 0.5, 0.0)
    film = Plane(cam.center, step, size, step)
    return draw(cam, film, p, t, code), step


def measure(frame, step):
    codes = frame.part
    if (
        codes.ndim != 2
        or frame.depth.shape != codes.shape
        or not 0.0 < step < 2.0
        or not np.isfinite(frame.depth[codes > 0]).all()
        or codes.min() < 0
        or codes.max() > 17
    ):
        raise ValueError("Missing or invalid visibility data")
    eye = (codes >= 14) & (codes <= 16)
    iris = (codes == 15) | (codes == 16)
    lining = (codes >= 1) & (codes <= 9)
    lid = (codes >= 10) & (codes <= 12)
    visible = eye | lining | lid
    if np.any(visible[[0, -1]]) or np.any(visible[:, [0, -1]]):
        raise ValueError("Clipped orbit")
    deep = (codes >= 3) & (codes <= 9)
    depths = frame.depth
    drop = np.zeros_like(depths)
    if np.any(lining):
        if not (eye | lid).any():
            raise ValueError("Unbounded opening")
        y, x = distance_transform_edt(
            ~(eye | lid), return_distances=False, return_indices=True
        )
        drop[lining] = depths[y[lining], x[lining]] - depths[lining]
    tunnel = lining & (drop > 3.0)

    def area(mask):
        return float(np.sum(mask) * step**2)

    return dict(
        globe=area(eye),
        iris=area(iris),
        opening=area(eye | lining),
        lining=area(lining),
        deep=area(deep),
        tunnel=area(tunnel),
        risk=area(deep | tunnel),
        maximum=float(drop.max(initial=0.0)),
        p95=float(np.percentile(drop[lining], 95)) if lining.any() else 0.0,
        worst=int(codes[lining].max(initial=0)),
        silhouette=area(lid),
    )
