"""Audit independent camera outputs. Pose agreement and cross-view agreement differ."""

import cv2
import numpy as np
from PIL import Image
from krea_camera import CAMERAS, project, INPUT, HOME, verify, read
from krea_review import edge_score, bank


def silhouette(rgb, threshold=14):
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[-1] != 3 or a.dtype != np.uint8:
        raise ValueError("Check RGB")
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    b = ((np.ptp(a, axis=2) > threshold) | (gray < 85)).astype("uint8")
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, areas, _ = cv2.connectedComponentsWithStats(b)
    if len(areas) < 2:
        raise ValueError("Empty frame")
    b = np.uint8(labels == 1 + areas[1:, 4].argmax())
    _, labels, areas, _ = cv2.connectedComponentsWithStats(1 - b)
    return (b > 0) | (areas[labels, 4] < 0.00015 * b.size)


def down(mask, width):
    return (
        cv2.resize(
            np.float32(mask), (width, width * 3 // 2), interpolation=cv2.INTER_AREA
        )
        >= 0.5
    )


def guide(name):
    node = read(name)["guide"]["inputs"]["image"]
    a = np.array(Image.open(INPUT / node).convert("RGB"))
    return np.any(a > 0, axis=2)


def pose(name):
    row = verify(name)
    target = Image.fromarray(np.uint8(guide(name)) * 255)
    with Image.open(HOME / (name + ".png")) as photo:
        result = edge_score(photo.convert("RGB"), target)
    return {**result, "photo": row["photo"], "samplerCached": row["samplerCached"]}


def overlap(a, b):
    return round(float((a & b).sum() / (a | b).sum()), 5)


def opposite(masks):
    return {
        a: overlap(masks[a], np.fliplr(masks[b]))
        for a, b in [("front", "rear"), ("right", "profile")]
        if a in masks and b in masks
    }


def hull(masks, radii=(0, 2, 4)):
    """Approximate joint silhouette support using actual camera transforms.

    Start rays at all foreground pixels in the front. Sweep world z in steps
    of one front pixel. Each point must hit all ten photographs with the
    given pixel allowance. A final one-pixel splat allows for grid sampling.
    No alignment or correspondence fitting. Run the exact guides too.
    """
    height, width = masks["front"].shape
    if set(masks) != set(CAMERAS) or height != width * 3 // 2:
        raise ValueError("The audit needs all ten fixed cameras")
    if any(m.dtype != bool or m.shape != (height, width) for m in masks.values()):
        raise ValueError("Binary silhouettes needed")
    cameras = {v: project(v, False)[0] for v in CAMERAS}
    factor = width / 5632
    step = 1 / (cameras["front"].scale * factor)

    def dist(m):
        return cv2.distanceTransform(np.uint8(~m), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    D = {v: dist(masks[v]) for v in CAMERAS}
    oy, ox = np.where(D["front"] <= max(radii))
    root = cameras["front"]
    x = (ox + 0.5 - root.offset[0] * factor) * step
    y = (root.offset[1] * factor - oy - 0.5) * step
    z = np.arange(-4.0, 4.01, step)
    maps = {v: np.full((height, width), np.inf, dtype="f") for v in CAMERAS}
    chunk = max(1, min(12, 1200000 // max(len(x), 1)))
    for start in range(0, len(z), chunk):
        slab = z[start : start + chunk]
        xyz = np.empty((len(x) * len(slab), 3), dtype="f")
        xyz[:, 0] = np.tile(x, len(slab))
        xyz[:, 1] = np.tile(y, len(slab))
        xyz[:, 2] = np.repeat(slab, len(x))
        miss = np.zeros(len(xyz), dtype="f")

        def projection(v):
            c = cameras[v]
            mat = c.R
            X, Y, Z = xyz.T
            rows = []
            for k, sign in enumerate([1, -1]):
                u = (mat[k, 0] * X + mat[k, 1] * Y + mat[k, 2] * Z) * (
                    sign * c.scale * factor
                ) + c.offset[k] * factor
                rows.append(np.floor(u).astype(np.int32))
            return rows

        for key in ("profile", "right", "rear", "front", *CAMERAS[1:3], *CAMERAS[6:]):
            u, v = projection(key)
            valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            miss[~valid] = np.inf
            miss[valid] = np.maximum(miss[valid], D[key][v[valid], u[valid]])
            good = miss <= max(radii)
            xyz, miss = xyz[good], miss[good]
            if not len(miss):
                break
        if not len(miss):
            continue
        for key in CAMERAS:
            u, v = projection(key)
            np.minimum.at(maps[key], (v, u), miss)
    maps = {
        key: cv2.erode(field, np.ones((3, 3), np.uint8)) for key, field in maps.items()
    }
    loss = {}
    for radius in radii:
        values = {
            v: round(float((maps[v][m] > radius).mean()), 5) for v, m in masks.items()
        }
        loss[str(radius)] = {
            "perView": values,
            "mean": round(float(np.mean(list(values.values()))), 5),
        }
    return dict(width=width, unsupported=loss, opposite=opposite(masks)), maps


def study(prefix, width=320, control=False, threshold=14, *, assembled=False):
    masks = {}
    for view in CAMERAS:
        if assembled:
            if control or prefix != "shape" or width > 1408:
                raise ValueError("Check assembled grid")
            from krea_catalog import OUT, files, digest

            name = files(view)["shape"]
            path = HOME / (name + ".png")
            if (
                digest(path)
                != bank.read(OUT / "catalog.json")["records"][view]["sha256"]["shape"]
            ):
                raise ValueError("Changed capture")
            with Image.open(path) as im:
                rgb = cv2.resize(
                    np.asarray(im), (1408, 2112), interpolation=cv2.INTER_AREA
                )
            mask = silhouette(rgb, threshold)
        else:
            name = prefix + view
            verify(name)
        if control:
            mask = guide(name)
        elif not assembled:
            mask = silhouette(
                Image.open(HOME / (name + ".png")).convert("RGB"), threshold
            )
        masks[view] = down(mask, width)
    row, maps = hull(masks)
    dest = HOME / "coverage"
    dest.mkdir(exist_ok=True)
    key = ("rig" if control else prefix) + str(width) + "_" + str(threshold)
    for view, m in masks.items():
        rgb = np.full((*m.shape, 3), 31, np.uint8)
        rgb[m] = [90, 193, 179]
        rgb[m & (maps[view] > 0)] = [137, 160, 197]
        rgb[m & (maps[view] > 2)] = [246, 193, 70]
        rgb[m & (maps[view] > 4)] = [251, 101, 110]
        Image.fromarray(rgb).save(dest / (key + view + ".png"))
    (dest / (key + ".json")).write_bytes(bank.encode(row))
    print(
        key,
        row["opposite"],
        [q["mean"] for q in row["unsupported"].values()],
        flush=True,
    )
    return row


if __name__ == "__main__":
    study("orla", control=True)
    for label in ("orla", "control", "scalp"):
        study(label)
