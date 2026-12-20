"""Test measured outline pixels against all other silhouettes, without a sculpt.

For each contour ray, sample possible positions in the registered volume.
Minimize the largest positive spill into another camera's background.
This is a numerical diagnostic, not an impossibility certificate. The exact
convex interval test in ray_support supplies a separate conservative bound.
"""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import csv

import cv2
import numpy as np
from assessment import read, name, CACHE_ROOT
from surface_support import sensor
from depth.registration import distance
from ray_support import interval, cone


@dataclass
class Source:
    key: str
    camera: object
    mask: np.ndarray
    path: np.ndarray
    sdf: np.ndarray
    source: str


def prepare(key, camera, domain, source=""):
    """Contours contain foreground pixel centres, including internal holes."""
    if domain.ndim != 2 or not domain.any() or domain.all():
        raise ValueError("Missing or undefined silhouette")
    paths = cv2.findContours(
        domain.astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )[0]
    xy = np.concatenate([p.reshape(-1, 2) for p in paths])
    w = domain.shape[1]
    # Keep one occurrence per centre, in traversal order.
    ids = np.unique(xy[:, 1] * w + xy[:, 0], return_index=True)[1]
    xy = xy[np.sort(ids)]
    d = distance(domain)
    d -= 0.5 * np.sign(d)
    return Source(key, camera, domain, xy, d / camera.scale, source)


def project_grid(c, p, v, z):
    """Project a batch of world lines, c.project(p+v*z), without a 3D tensor."""
    k = getattr(c, "inverse_distance", 0.0)
    intercept = p @ c.R.T
    slope = v @ c.R.T
    centre = c.offset[:2]
    inv = 1.0
    if k:
        centre = c.center
        intercept -= c.origin @ c.R.T
        denom = 1.0 - k * (intercept[:, 2:] + slope[:, 2:] * z)
        inv = np.divide(1.0, denom, out=np.full_like(denom, np.nan), where=denom > 0.0)
    x = centre[0] + c.scale * (intercept[:, 0:1] + slope[:, 0:1] * z) * inv
    y = (
        centre[1]
        - c.scale
        * getattr(c, "aspect", 1.0)
        * (intercept[:, 1:2] + slope[:, 1:2] * z)
        * inv
    )
    return np.float32(x), np.float32(y)


def search(a, xy, views, center, extent, *, samples=129, polish=3):
    """Find a witness on each ray. Adjacent columns are successive depth samples."""
    if samples < 3 or len(views) < 1 or extent <= 0 or polish < 0:
        raise ValueError("Invalid support search")
    mid = np.full(len(xy), a.camera.project(center)[2])
    p = a.camera.unproject(np.column_stack([xy, mid]))
    v = a.camera.unproject(np.column_stack([xy, mid + 1.0])) - p
    stride = 2.0 * extent / (samples - 1.0)
    z = np.broadcast_to(
        np.linspace(-extent, extent, samples, dtype="f"), (len(p), samples)
    )
    for k in range(polish + 1):
        active = np.full(z.shape, np.inf, "f")
        owner = np.zeros_like(active, dtype="i")
        if lens := getattr(a.camera, "inverse_distance", 0.0):
            active[lens * (mid[:, None] + z - a.camera.offset[2]) >= 1.0] = -np.inf
        for index, b in enumerate(views):
            x, y = project_grid(b.camera, p, v, z)
            h, w = b.mask.shape
            g = cv2.remap(
                b.sdf, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            # If a ray exits the measured frame, account for the distance to
            # that border as well as the nearest measured silhouette.
            overflow = np.hypot(
                np.maximum(-x, x - w + 1).clip(0), np.maximum(-y, y - h + 1).clip(0)
            )
            g = np.where(
                overflow > 0,
                -np.hypot(overflow / b.camera.scale, np.minimum(g, 0.0)),
                g,
            )
            g[~np.isfinite(x) | ~np.isfinite(y)] = -np.inf
            owner[g < active] = index
            np.minimum(g, active, out=active)
        pair = np.arange(len(p)), np.argmax(active, axis=1)
        best = z[pair]
        if k == polish:
            if not np.isfinite(active[pair]).all():
                raise ValueError("No common positive camera distances in search range")
            return -active[pair], mid + best, owner[pair]
        z = np.clip(
            best[:, None] + np.linspace(-stride, stride, 9, dtype="f"), -extent, extent
        )
        stride /= 4.0


def evaluate(images, span, *, step=4, extent=3.0, planes=True, report=None):
    if (
        len(images) < 2
        or len({e.key for e in images}) != len(images)
        or step < 1
        or span <= 0
    ):
        raise ValueError("Expected registered views at a positive scale")
    center = np.median(
        [
            s.camera.unproject(np.r_[s.path.mean(axis=0), s.camera.offset[2]])
            for s in images
        ],
        axis=0,
    )
    if planes:
        planes_by_view = [cone(e.camera, e.mask) for e in images]
    for i, a in enumerate(images):
        others = [e for j, e in enumerate(images) if j != i]
        xy = a.path[::step]
        result = []
        for start in range(0, len(xy), 1024):
            result.append(
                search(a, xy[start : start + 1024], others, center, span * extent)
            )
        spill, z, owner = map(np.concatenate, zip(*result))
        if planes:
            low, high = interval(
                a.camera,
                xy,
                np.vstack([q for j, q in enumerate(planes_by_view) if j != i]),
            )
            empty = low > high
        else:
            empty = None
        if report is not None:
            report[a.key] = np.column_stack(
                [xy, spill, z, owner, *([empty] if planes else [])]
            )
        lost = spill > 0.0
        amount = spill.clip(min=0.0)
        worst = amount.argmax()
        yield dict(
            view=a.key,
            source=a.source,
            contour=len(a.path),
            stride=step,
            rays=len(xy),
            outside=int(lost.sum()),
            emptyConvex=int(empty.sum()) if planes else None,
            atOneMm=int((spill > 1.0).sum()),
            atFiveMm=int((spill > 5.0).sum()),
            nearEnd=int(
                (abs(z - a.camera.project(center)[2]) > span * extent * 0.99).sum()
            ),
            meanMm=float(amount.mean()),
            p95Mm=float(np.percentile(amount, 95)),
            peakMm=float(amount.max()),
            peakX=int(xy[worst, 0]),
            peakY=int(xy[worst, 1]),
            blockedBy=others[owner[worst]].key,
        )


def observations(person, seed, tag):
    folder = CACHE_ROOT / "sheets" / name(person) / f"{seed}-clean"
    span = read(folder / "registered/cameras.json")["span"]
    path = folder / name(tag) / "sculpt"
    card = read(path / "card.json")
    images = []
    for k in card["used"]:
        camera, mask, _, _, _, _, audit = sensor(folder, person, card, k, path)
        images.append(prepare(k, camera, mask, audit["source"]))
    return images, span


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("case", type=name)
    cli.add_argument("tag", type=name)
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--stride", type=int, default=4)
    cli.add_argument("--out", type=Path, required=True)
    parsed = cli.parse_args()
    cv2.setNumThreads(1)
    items, span = observations(parsed.case, parsed.seed, parsed.tag)
    report = {}
    parsed.out.parent.mkdir(parents=True, exist_ok=True)
    with parsed.out.open("w") as stream:
        writer = None
        for row in evaluate(items, span, step=parsed.stride, report=report):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            print(
                row["view"],
                row["rays"],
                row["emptyConvex"],
                row["atOneMm"],
                row["atFiveMm"],
                round(row["p95Mm"], 2),
                round(row["peakMm"], 2),
                row["peakX"],
                row["peakY"],
                row["blockedBy"],
                flush=True,
            )
    np.savez_compressed(
        CACHE_ROOT / (parsed.case + "-" + parsed.out.stem + ".npz"), **report
    )
