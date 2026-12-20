"""Audit projected widths when the source's depth can move freely.

The source pixel remains fixed. For each of its rays intersect the convex
hulls of the other views, then traverse every pixel boundary of the actual
masks in the surviving interval. A nonempty interval is necessary but does
not certify visibility, correspondence or proximity to a true surface.
This diagnostic does not move a camera, vertex or mask used in evaluation.
"""

from argparse import ArgumentParser
import csv
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from assessment import read, name, CACHE_ROOT
from surface_support import sensor
from range_support import lower_edge, probes
from ray_support import interval, cone
from ray_witness import common, walk


def displacement(c, xy, z, others, *, span, travel=4.0):
    """Minimum absolute change (model units) to enter all silhouettes.

    A closed positive-width interval suffices. Subpixel contact only at a
    single boundary is not a supported interval. Keep the two failure counts.
    """
    if not others or len(xy) != len(z) or span <= 0 or travel <= 0:
        raise ValueError("Invalid ray support request")
    low, high = interval(c, xy, np.vstack([r[2] for r in others]))
    low = np.maximum(low, z - travel * span)
    high = np.minimum(high, z + travel * span)
    possible = low < high
    ids = np.flatnonzero(possible)
    out = np.full(len(z), np.inf)
    lo = c.unproject(np.column_stack((xy[ids], low[ids])))
    hi = c.unproject(np.column_stack((xy[ids], high[ids])))
    for index, a, b in zip(ids, lo, hi):
        bounds = (low[index], high[index])
        runs = [bounds]
        ends = np.stack([a, b])
        for camera, mask, _ in others:
            runs = common(runs, walk(camera, mask, ends, bounds))
            if not runs:
                break
        if runs:
            out[index] = min(max(0.0, x - z[index], z[index] - y) for x, y in runs)
    return possible, out


def check(person, tag, seed, *, padding=(0.0, 0.025), travel=4.0, start=-1.96):
    root = CACHE_ROOT / "sheets" / name(person) / f"{seed}-clean"
    span = read(root / "registered/cameras.json")["span"]
    folder = root / name(tag) / "sculpt"
    card = read(folder / "card.json")
    front = SimpleNamespace(R=np.array(card["cameras"]["front"]["R"]))
    checks = []
    frames = {}
    for view in card["used"]:
        c, m, vd, _, z, _, audit = sensor(root, person, card, view, folder)
        frames[view] = (c, m)
        tol = audit["rays"]["agreement"]["depth"]["tolerance"]
        if abs(c.R[2, 1]) > 0.5:
            continue
        for label, xy, d in (
            *probes(c, m, vd, z, front, span),
            *lower_edge(c, m, vd, z, span, start),
        ):
            checks.append((view, label, c, xy, d, tol, audit["source"]))
    for p in padding:
        masks = {}
        for key, (cam, m) in frames.items():
            w = 2 * int(np.ceil(cam.scale * span * p)) + 1
            widened = (
                cv2.dilate(np.uint8(m), np.ones((w, w), "B")).astype(bool)
                if w > 1
                else m
            )
            masks[key] = (cam, widened, cone(cam, widened))
        for view, label, c, xy, z, tol, src in checks:
            others = [r for k, r in masks.items() if k != view]
            coarse, change = displacement(c, xy, z, others, span=span, travel=travel)
            finite = np.isfinite(change)
            yield dict(
                case=person,
                view=view,
                source=src,
                region=label,
                padRatio=p,
                travel=travel,
                rays=len(xy),
                convexEmpty=int((~coarse).sum()),
                empty=int((~finite).sum()),
                needRangeChange=int((finite & (change > tol)).sum()),
                inRange=int((change <= tol).sum()),
                medianShift=float(np.median(change[finite])) if finite.any() else None,
                p95Shift=float(np.percentile(change[finite], 95))
                if finite.any()
                else None,
            )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("case", type=name)
    cli.add_argument("tag", type=name)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--start", type=float, default=-1.96)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    with args.out.open("x") as stream:
        writer = None
        for row in check(args.case, args.tag, args.seed, start=args.start):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(
                row["padRatio"],
                row["view"],
                row["region"],
                row["empty"],
                row["needRangeChange"],
                row["inRange"],
                flush=True,
            )
