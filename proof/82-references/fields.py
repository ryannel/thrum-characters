"""Check map orientation against outer boundaries and predicted depth slopes."""

import cv2
import numpy as np
from bank import BANK, read, LOCK, verify, sources, layout
from sculpt.store import Cache, key
from measure import cell, component, iou
from PIL import Image


def metrics(colour, depth, normals, cut=False, neck=False):
    """Report raw sign errors even if a deterministic decode can correct them."""
    m, _, _ = component(colour)
    gray = depth.astype("f").mean(2)
    nv = (normals.astype("f") - 127.5) * np.array([-1, 1, 1], "f")
    nv /= np.linalg.norm(nv, axis=2, keepdims=True)
    d = gray > 8
    n = normals[:, :, 2] > 96
    valid = m & d & n
    dist = cv2.distanceTransform(m.astype("uint8"), cv2.DIST_L2, 5)
    # Downward image coordinate is negative camera y. The outward normal
    # at a silhouette points towards decreasing distance to the boundary.
    dy, dx = np.gradient(cv2.GaussianBlur(dist, (5, 5), 1))
    gy, gx = np.gradient(cv2.GaussianBlur(gray, (7, 7), 1.3))
    edge = valid & (dist >= 2) & (dist <= 7)
    if cut:
        # A cropped limb ends in a transverse cut, not an occluding contour.
        # Exclude only the proximal 5% of each isolated hand or foot.
        yy = np.where(m)[0]
        edge[: int(yy.min() + 0.05 * np.ptp(yy))] = False
    if neck:
        # A cropped neck ends across a surface, not where that surface turns
        # away from the camera. Retain all interior depth slope votes.
        yy = np.where(m)[0]
        edge[int(yy.max() - 0.10 * np.ptp(yy)) :] = False
    interior = valid & (dist > 7)
    result = dict(
        depthIoU=round(iou(m, d), 4),
        normalIoU=round(iou(m, n), 4),
        levels=np.percentile(gray[valid], [5, 50, 95]).round(2).tolist(),
    )
    for i, axis in enumerate(("x", "y")):
        a = nv[:, :, i]
        b = [-dx, dy][i]
        c = [-gx, gy][i]

        def vote(v, use):
            dots = (a * v)[use & (np.abs(a) > 0.15)]
            return (
                [round(float((dots > 0).mean()), 4), len(dots)]
                if len(dots)
                else [None, 0]
            )

        result[axis] = dict(
            edge=vote(b, edge & (np.abs(b) > 0.68)),
            slope=vote(c, interior & (np.abs(c) > 0.35)),
        )
    return result


def sheet(name, role, spec=None):
    paths = sources(name, role)
    spec = spec or read(LOCK)[name][role]
    verify(name, role, spec)
    grid, names = layout(role)
    result = {}
    with (
        Image.open(paths["colour"]) as src,
        Image.open(paths["normal"]) as normal,
        Image.open(paths["depth"]) as depth,
    ):
        if src.size != normal.size or src.size != depth.size:
            raise ValueError("Different grids")
        for i, k in enumerate(names):
            box = cell(src, i, grid)
            ratio = 900 / max(box[2] - box[0], box[3] - box[1])
            size = tuple(round(q * ratio) for q in (box[2] - box[0], box[3] - box[1]))
            result[k] = metrics(
                *(
                    np.asarray(
                        im.crop(box).convert("RGB").resize(size, Image.Resampling.BOX)
                    )
                    for im in [src, depth, normal]
                ),
                cut=role.endswith(("-detail", "-extremities")),
            )
    return result


def orientation(diagnostics):
    """Only decode an axis when both tests agree in every cell."""
    result = {}
    for axis in ["x", "y"]:
        votes = [
            m[axis][source]
            for m in diagnostics.values()
            for source in ["edge", "slope"]
        ]
        if not votes or any(n < 60 or v is None for v, n in votes):
            result[axis] = "unknown"
        elif all(v > 0.7 for v, n in votes):
            result[axis] = "keep"
        elif all(v < 0.3 for v, n in votes):
            result[axis] = "invert"
        else:
            result[axis] = "unknown"
    return result


def correct(raw, signs):
    """Reflect channels around 127.5 only at valid normal pixels."""
    if set(signs) != {"x", "y"} or set(signs.values()) - {"keep", "invert"}:
        raise ValueError("Unresolved normal encoding")
    valid = raw[:, :, 2] > 96
    out = raw.copy()
    for i, k in enumerate(["x", "y"]):
        if signs[k] == "invert":
            out[:, :, i][valid] = 255 - raw[:, :, i][valid]
    return out


def canonical_sources(name, role, spec):
    files = sources(name, role)
    axes = spec.get("axes", {})
    if "unknown" in axes.values():
        raise ValueError("Unresolved normal encoding")
    if "invert" in axes.values():
        # The original hash is verified upstream. The corrected image has its own hash.
        cache = Cache(BANK, False)

        def write(out):
            with Image.open(files["normal"]) as im:
                Image.fromarray(correct(np.asarray(im.convert("RGB")), axes)).save(
                    out / "normal.png", compress_level=2
                )
            return True

        fingerprint = key(["normal-axis-v1", spec["files"]["normal"], axes])
        folder, _ = cache.stage("axes", fingerprint, write)
        files["normal"] = folder / "normal.png"
    return files


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps({r: sheet(sys.argv[1], r) for r in sys.argv[2:]}, indent=2))
