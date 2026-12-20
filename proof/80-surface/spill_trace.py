"""Identify the exported geometry responsible for every out-of-mask pixel.

A screen-space bump can be the edge of a remote part of the object.
Trace the visible triangle and unproject to the source camera's world
frame. Keep the same round trip through the viewer's front coordinates
as the full native audit. Never remove an inferred surface from the score.
"""

import csv
from argparse import ArgumentParser
from pathlib import Path
import cv2
import numpy as np
from assessment import name, require, CACHE_ROOT, verify_mesh
from surface_support import sensor
from clay.neutral_export import read as load
from depth.section import raster_camera


def locations(cam, hit, z, mask, boundary):
    if (
        hit.shape != mask.shape
        or hit.shape != z.shape
        or hit.ndim != 2
        or mask.dtype != np.bool_
        or boundary < 1
    ):
        raise ValueError("Mismatched sensor grids or missing skin")
    selected = (hit >= 0) & ~mask
    k, lab, boxes, _ = cv2.connectedComponentsWithStats(
        selected.astype("B"), connectivity=8
    )
    for i in sorted(range(1, k), key=lambda j: -int(boxes[j, 4])):
        x, y, w, h, num = map(int, boxes[i])
        py, px = np.nonzero(lab[y : y + h, x : x + w] == i)
        py += y
        px += x
        depth = z[py, px]
        xyz = cam.unproject(np.column_stack([px, py, depth]))
        ids = hit[py, px]
        if not np.isfinite(xyz).all() or len(ids) != num:
            raise ValueError("Invalid visible sample")
        box = np.percentile(xyz, [5, 50, 95], axis=0)
        yield dict(
            x=x,
            y=y,
            width=w,
            height=h,
            pixels=num,
            skin=int(np.count_nonzero(ids < boundary)),
            inferred=int(np.count_nonzero(ids >= boundary)),
            triangleCount=len(np.unique(ids)),
            depthMedian=float(np.median(depth)),
            **{
                axis + q: float(box[j, l])
                for j, q in enumerate(("05", "50", "95"))
                for l, axis in enumerate("XYZ")
            },
        )


def inspect(case, seed, tag, views):
    from third import lens

    root = CACHE_ROOT / "sheets" / name(case) / f"{seed}-clean"
    folder = root / name(tag) / "sculpt"
    _, card = verify_mesh(root, folder, case, seed, 10)
    v, t, _ = load(folder / "head.glb")
    first = lens(card["cameras"]["front"])
    p = first.unproject(np.float32(first.project(v)))
    for k in views or card["used"]:
        cam, mask, *_, audit = sensor(root, case, card, k, folder)
        hit, _, z = raster_camera(
            cam,
            np.float32(cam.project(p)),
            t,
            *mask.shape[::-1],
            exterior_only=card["exteriorOnly"],
        )
        stats = audit["rays"]
        rows = list(locations(cam, hit, z, mask, card["baseDisk"]["triangles"]))
        require(
            sum(r["pixels"] for r in rows) == stats["spill"]["pixels"]
            and sum(r["inferred"] for r in rows) == stats["baseDisk"]["outside"]
            and np.count_nonzero((hit >= 0) & mask) == stats["covered"],
            "Different raster coverage",
        )
        print(
            case,
            k,
            len(rows),
            stats["spill"]["pixels"],
            stats["baseDisk"]["outside"],
            flush=True,
        )
        for rank, r in enumerate(rows, 1):
            yield dict(
                case=case,
                export=card["key"],
                view=k,
                source=audit["source"],
                rank=rank,
                **r,
            )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("case", type=name)
    cli.add_argument("tag", type=name)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--seed", default=137, type=int)
    cli.add_argument("--views", nargs="+", type=name)
    a = cli.parse_args()
    cv2.setNumThreads(1)
    records = list(inspect(a.case, a.seed, a.tag, a.views))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        if records:
            table = csv.DictWriter(f, fieldnames=records[0])
            table.writeheader()
            table.writerows(records)


if __name__ == "__main__":
    main()
