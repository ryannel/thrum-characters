"""Audit two real exports on an unchanged sensor, with each camera held fixed in turn.

The optional inspection windows are pixel coordinates on the original sensor.
This script reads verified meshes. Nothing here is an input to calibration or fitting.
"""

import argparse
import os
from pathlib import Path
import sys
import numpy as np
from atlas import location, ROOT
from study import key


def summary(data):
    if not len(data):
        return None
    return dict(n=len(data), median=float(np.median(data)), p95=float(np.percentile(data, 95)))


def stats(hit, depth, shading, geometric, source, field, rects):
    from depth.inspection import angle
    from inspect_pair import largest, CODES
    from base import unit

    h, w = hit.shape
    domain = source["domain"]
    seen = hit >= 0
    valid = source["normalValid"] & domain
    depth_ok = source["valid"] & domain & np.isfinite(field)
    normal = unit((source["normal"].astype("f") - 127.5) / CODES)
    n = angle(normal, shading)
    g = angle(normal, geometric)
    err = depth - field
    end = int(np.nonzero(domain.any(axis=1))[0][-1])
    out = {}
    for left, top, width, height in [(0, 0, w, h), *rects]:
        if not (0 <= left < left + width <= w and 0 <= top < top + height <= h):
            raise ValueError("Inspection rectangle outside the image")
        sl = np.s_[top : top + height, left : left + width]
        ok = valid[sl] & seen[sl]
        dz = err[sl][depth_ok[sl] & seen[sl]]
        diff = (~domain[sl]) & seen[sl]
        # Always include the full frame. Report geometry past the sensor cut
        # as a subset of the excess, not as free extra coverage.
        beyond = diff & (np.arange(top, top + height)[:, None] > end)
        row = dict(
            domain=int(domain[sl].sum()),
            missed=int((domain[sl] & ~seen[sl]).sum()),
            excess=int(diff.sum()),
            pastLastRow=int(beyond.sum()),
            noNormal=int((domain[sl] & ~valid[sl]).sum()),
            noDepth=int((domain[sl] & ~depth_ok[sl]).sum()),
            normal=summary(n[sl][ok]),
            triangle=summary(g[sl][ok]),
            depth=summary(abs(dz)),
            signedMedian=float(np.median(dz)) if len(dz) else None,
        )
        for label, field1 in [("map", n), ("surface", g)]:
            parts = largest((field1[sl] > 40.0) & ok)
            for box in parts["largest"]:
                box[0] += left
                box[1] += top
            row[label + "Over40"] = parts
        out[",".join(map(str, [left, top, width, height]))] = row
    return out


def compare(s, names, view, rects):
    from front import CACHE, read
    from locked import unpack
    from run_pair import decoded
    from inspect_pair import render
    from third import lens, checked_pair
    from hashlib import sha256

    fields = decoded(s, view)
    frames = {}
    surfaces = {}
    rows = {}
    with np.load(s.native / (view + ".npz"), allow_pickle=False) as data:
        source = {k: data[k] for k in ("domain", "valid", "normal", "normalValid")}
    for k in names:
        card = read(CACHE / (k + "-card.json"))
        record = read(CACHE / (k + "-report.json"))
        verified = read(CACHE / (k + "-verified.json"))
        _, pair, _, _ = checked_pair(s, verified['base'] if view=='above' else k)
        if view=='above' and (verified['prior']!=pair['key'] or card['sheet']!=s.raw['inputs']['sheet']):
            raise ValueError("Mismatched crown parent")
        if (
            record["source"] != s.raw["views"][view]["pack"]
            or record["view"] != view
            or record["export"] != card["key"]
            or verified["key"] != card["key"]
        ):
            raise ValueError("Need verified exports from one measurement")
        surfaces[k] = dict(export=card["key"], front=record["portrait"])
        frames[k] = record["camera"]
    for k in names:
        card = read(CACHE / (k + "-card.json"))
        mesh = unpack(card)
        fingerprint = sha256()
        for value in mesh:
            fingerprint.update(memoryview(np.ascontiguousarray(value)))
        if fingerprint.hexdigest()[:16] != card["key"]:
            raise ValueError("Mesh fingerprint changed")
        first = lens(surfaces[k]["front"])
        rows[k] = {}
        for frame in names:
            cam = lens(frames[frame])
            hit, d, n, g = render(cam, first, s.shape(view), *mesh, geom=True)
            rows[k][frame] = stats(hit, d, n, g, source, fields["raw"], rects)
            print(
                k,
                "through",
                frame,
                [
                    (
                        loc,
                        r["missed"],
                        r["excess"],
                        r["mapOver40"]["pixels"],
                        r["surfaceOver40"]["pixels"],
                    )
                    for loc, r in rows[k][frame].items()
                ],
                flush=True,
            )
            del hit, d, n, g
        del mesh
    return dict(
        view=view,
        subject=s.name,
        sheet=s.raw["inputs"]["sheet"],
        source=s.raw["views"][view]["pack"],
        orientations=frames,
        surfaces=surfaces,
        units=dict(
            angles="degrees", depth="model mm", windows="left,top,width,height (sensor pixels)"
        ),
        interpretation="Rows identify the exported geometry. Columns identify the calibrated camera. Only the diagonal is shown live.",
        scores=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", type=key)
    parser.add_argument("before", type=key)
    parser.add_argument("after", type=key)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", type=key, default="clean")
    parser.add_argument("--view", choices=("left45", "above"), default="left45")
    parser.add_argument("--window", action="append", nargs=4, type=int, default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.before == args.after:
        parser.error("Choose different exports")
    os.environ["THRUM_OFFLINE"] = "1"
    os.environ["THRUM_MERGE_CACHE"] = str(location(args.name, args.seed, args.variant))
    sys.path.append(str(ROOT / ".cache/surface80/deps"))
    from single import Single
    from front import save

    result = compare(Single(args.name), (args.before, args.after), args.view, args.window)
    save(args.out, result)


if __name__ == "__main__":
    main()
