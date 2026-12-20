"""Cross-project the source alone at each separated outline component.

All intervals use fixed camera intrinsics and extrinsics. Convex support
is conservative, reported separately from actual pixel membership. The
padded variant is a sensitivity check, not an evaluation tolerance.
"""

from argparse import ArgumentParser
import csv
from pathlib import Path
import cv2
import numpy as np
from assessment import read, name, CACHE_ROOT
from surface_support import sensor
from layer_audit import classify
from ray_support import cone, interval, inside


def sources(person, reference, views, against, seed=137):
    root = CACHE_ROOT / "sheets" / name(person) / f"{seed}-clean"
    span = read(root / "registered/cameras.json")["span"]
    folder = root / name(reference) / "sculpt"
    card = read(folder / "card.json")
    targets = {}
    for view in against:
        c, m, *_ = sensor(root, person, card, view, folder)
        targets[view] = (c, m, cone(c, m), cone(c, m, padding=c.scale * span * 0.05))
    for k in views:
        c, m, vd, _, z, _, audit = sensor(root, person, card, k, folder)
        far, half, _ = classify(m, vd, z, c.scale * span, span)
        y, x = np.nonzero(far)
        if not len(x):
            print(k, "no layers", flush=True)
            continue
        xy = np.column_stack([x, y])
        measured = z[y, x]
        split = half[y, x]
        world = c.unproject(np.column_stack([xy, measured]))
        selected = [v for v in against if v != k]
        native = {v: inside(*targets[v][:2], world) for v in selected}

        # Results are unchanged when adding 3D assets, changing their
        # topology or moving their vertices. No mesh has been read.
        def bounds(i):
            return interval(c, xy, np.vstack([targets[v][i] for v in selected]))

        lo, hi = bounds(2)
        relaxed_lo, relaxed_hi = bounds(3)
        empty = lo > hi
        incompatible = lo >= split
        delta = np.maximum(0.0, np.maximum(lo - measured, measured - hi))
        if np.any((relaxed_lo > relaxed_hi) & ~empty):
            raise ValueError("Non-monotone silhouette bounds")
        count, labels, prop, _ = cv2.connectedComponentsWithStats(np.uint8(far))
        ids = labels[y, x]
        indices = np.argsort(-prop[1:, 4], kind="stable") + 1
        for i in [0, *indices]:
            rows = (ids == i) if i else np.ones(len(x), bool)

            def tally(test):
                return int(np.count_nonzero(rows & test))

            def med(value, where=rows):
                return round(float(np.median(value[where])), 3) if where.any() else ""

            ok = rows & ~empty
            result = dict(
                person=person,
                view=k,
                source=audit["source"],
                component=int(i),
                x=int(x[rows].min()),
                y=int(y[rows].min()),
                width=int(np.ptp(x[rows]) + 1),
                height=int(np.ptp(y[rows]) + 1),
                pixels=int(rows.sum()),
                worldX=med(world[:, 0]),
                worldY=med(world[:, 1]),
                worldZ=med(world[:, 2]),
                insideAll=tally(np.logical_and.reduce(list(native.values()))),
                **{
                    "inside_" + v: tally(native[v]) if v in native else ""
                    for v in against
                },
                measuredOutside=tally(delta > 0),
                noDepth=tally(empty),
                noFarDepth=tally(empty | incompatible),
                minCorrectionMm=med(delta, ok),
                possible=int(ok.sum()),
                paddedNoDepth=tally(relaxed_lo > relaxed_hi),
                paddedNoFar=tally((relaxed_lo > relaxed_hi) | (relaxed_lo >= split)),
            )
            if i == 0 or i in indices[:2]:
                print(
                    k,
                    *(
                        result[field]
                        for field in (
                            "component",
                            "pixels",
                            "insideAll",
                            "measuredOutside",
                            "noDepth",
                            "noFarDepth",
                            "minCorrectionMm",
                            "paddedNoDepth",
                            "paddedNoFar",
                        )
                    ),
                    flush=True,
                )
            yield result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("person", type=name)
    cli.add_argument("reference", type=name)
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--views", type=name, nargs="+", default=["left135", "right135"])
    cli.add_argument(
        "--against", type=name, nargs="+", default=["front", "left", "right", "rear"]
    )
    cli.add_argument("--out", type=Path, required=True)
    arg = cli.parse_args()
    with arg.out.open("w") as stream:
        writer = None
        for row in sources(
            arg.person, arg.reference, arg.views, arg.against, seed=arg.seed
        ):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
