"""Passive measurements of the same reference columns after each fit operation.

The measured region never enters reconstruct. At the end compare the replay
with the actual export. Reject a different recipe, calibration or storage drift.
"""

from argparse import ArgumentParser
import csv
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import cv2
import numpy as np
from assessment import read, name, require, CACHE_ROOT, ROOT, verify_mesh
from foreground_trace import select, compare
from local_review import windows
from surface_support import sensor
from depth.section import raster_camera
from clay.neutral_export import read as load


def observer(folder, root, person, card, views, span):
    front = SimpleNamespace(R=np.array(card["cameras"]["front"]["R"]))
    frames = {}
    for view in views:
        c, m, vd, _, z, _, audit = sensor(root, person, card, view, folder)
        for label, (x, y, w, h) in windows(c, m.shape, front, span).items():
            if label.endswith("-whole") or label == "all":
                continue
            rev = -1 if label.endswith("-top") else 1
            r = np.s_[y : y + h, x : x + w]
            probe = select(m[r][::rev], vd[r][::rev], z[r][::rev], c.scale, span)
            frames[view, label] = (
                c.resample(1.0, origin=(x, y)),
                w,
                h,
                rev,
                probe,
                audit["source"],
                vd[r],
                z[r],
            )

    def observe(step, op, v, t):
        for (view, label), (c, w, h, rev, probe, source, vd, z) in frames.items():
            f, _, d = raster_camera(
                c, np.float32(c.project(v)), t, w, h, exterior_only=True
            )
            valid = f >= 0
            stats = compare(probe, valid[::rev], d[::rev], c.scale, span)
            yield dict(
                case=person,
                export=card["key"],
                view=view,
                source=source,
                region=label,
                step=step,
                operation=op,
                points=len(v),
                **stats,
                missed=int((vd & ~valid).sum()),
                tooFar=int((vd & valid & (d - z < -0.2 * span)).sum()),
            )

    return observe


def replay(person, tag, views, out, seed=137):
    root = CACHE_ROOT / "sheets" / name(person) / f"{seed}-clean"
    os.environ["THRUM_MERGE_CACHE"] = str(root)
    os.environ["THRUM_MERGE_REPORT"] = str(root / "verified")
    from run_pair import CACHE, inputs
    from shape_check import with_tone
    from clay.neutral import neutral
    from clay.sculpt import reconstruct
    from make_heads import surface_plates, signature
    from material_sculpt import seed as build_support, apply
    from finish import close

    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    require(CACHE == root, "Wrong capture")
    folder = root / name(tag) / "sculpt"
    count = read(folder / "card.json")["stage"]
    stamp, card = verify_mesh(root, folder, person, seed, count)
    recipe = stamp["recipe"]
    if "refinement" not in recipe:
        require(stamp["recipeSource"] == signature(), "Replay needs original code")
    s = inputs(person)
    images = with_tone(s, surface_plates(s, stamp["calibration"], recipe))
    require(
        all(e.camera.record() == card["cameras"][e.name] for e in images),
        "Different calibration",
    )
    span = s.fixture.span
    observe = observer(folder, root, person, card, views, span)
    writer = None
    step = 0

    def inspect(op, v, t):
        nonlocal writer, step
        rows = list(observe(step, op, v, t))
        if writer is None:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
        writer.writerows(rows)
        out.flush()
        print(
            "Observed",
            step,
            op,
            *[
                f"{r['view']} {r['absent']}/{r['median']:.2f}"
                for r in rows
                if r["region"] == "positiveX-bottom" and r["median"] is not None
            ],
            flush=True,
        )
        step += 1

    def enter(frame, event, arg):
        if event != "call" or frame.f_code not in (
            reconstruct.__code__,
            apply.__code__,
        ):
            return None
        index = 0

        def inside(f, event, arg):
            nonlocal index
            info = f.f_locals
            entries = info.get("log", ())
            if len(entries) > index:
                op = entries[-1]["step"]
                if len(entries) == index + 1 and op not in (
                    "clearance",
                    "snapshot",
                    "retain",
                    "sleeve",
                ):
                    inspect(op, info["v"], info["t"])
                index = len(entries)
            return inside

        return inside

    old = sys.gettrace()
    try:
        if "refinement" in recipe:
            spec = recipe["refinement"]
            sys.settrace(enter)
            v, t, exterior, log = build_support(
                ROOT / "sources" / person, s, images, recipe, spec
            )
            v, t, _ = apply(v, t, images, span, exterior, spec)
            v, t, _ = close(v, t, span, spec, [])
        else:
            v, t, n, initial = neutral(
                ROOT / "sources" / person, s.path, s.cal, images[:count], debug=False
            )
            inspect("initial", v, t)
            sys.settrace(enter)
            v, t, n, log, exterior = reconstruct(
                v, t, n, images, span, recipe["steps"], used=count, debug=True
            )
    finally:
        sys.settrace(old)
    inspect("before storage", v, t)
    x, y, _ = load(folder / "head.glb")
    inspect("stored", x, y)
    require(v.shape == x.shape and np.array_equal(t, y), "Different export topology")
    drift = np.max(np.linalg.norm(x - v, axis=1))
    print("Maximum storage drift", drift, flush=True)
    require(drift < 1.0e-5 * span, "Different replay surface")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("case", type=name)
    cli.add_argument("tag", type=name)
    cli.add_argument("--views", type=name, nargs="+", required=True)
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    with a.out.open("w") as out:
        replay(a.case, a.tag, a.views, out, a.seed)
