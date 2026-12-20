"""Observe the fitting loop at operation boundaries, then check replay identity.

Run from the root with a verified ten-view export. The 0.007 span grid is
for localising an error, never a substitute for the native comparison.
"""

import argparse
import os
import sys
from make_heads import name, CACHE_ROOT, HERE, ROOT, signature, stamp_build


def main(args):
    folder = CACHE_ROOT / "sheets" / args.person / f"{args.seed}-clean"
    os.environ.update(
        THRUM_MERGE_CACHE=str(folder),
        THRUM_MERGE_REPORT=str(folder / "verified"),
        THRUM_OFFLINE="1",
        MPLCONFIGDIR=str(ROOT / ".cache/mpl"),
    )
    sys.path.extend([str(HERE.parent / "78-depth"), str(CACHE_ROOT / "deps")])
    from run_pair import CACHE, inputs
    from shape_check import plates, from_viewer
    from clay.sculpt import reconstruct
    from depth.shell.surface import normals
    from depth.inspection import angle
    import numpy as np
    from assessment import verify_mesh

    s = inputs(args.person)
    from shape_check import with_tone
    from clay.neutral import neutral
    from depth.shell.outline import constraints
    from depth.shell.match import raster_normals
    from local_review import windows, turns
    from pathlib import Path
    import cv2
    from time import monotonic

    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    start = monotonic()
    path = CACHE / (args.tag + "-10") / "sculpt"
    stamp, parent = verify_mesh(CACHE, path, args.person, args.seed, 10)
    if stamp["recipeSource"] != signature() or stamp != stamp_build(
        s, stamp["recipe"], stamp["calibration"], 10
    ):
        raise ValueError("Different solver, data or calibration")
    cal = parent["calibration"]
    images = with_tone(s, plates(s, cal))
    recipe = stamp["recipe"]
    span = s.fixture.span
    ref = {}
    for e in images:
        if e.name not in args.views:
            continue
        c, m, sdf, z, n, valid, r = constraints(e, span * 0.007)
        on = (valid > 0.60) & m
        rect = windows(c, m.shape, images[0].camera, span)[args.area]
        x, y, w, h = rect
        roi = np.s_[y : y + h, x : x + w]
        R, A = turns(n, on, c.scale * span * 0.024)
        ref[e.name] = (c, m, z, n, on, roi, R, A)

    def measure(index, op, v, t, count, exterior):
        nv = normals(v, t)
        result = []
        for e, (c, m, z, n, on, roi, R, A) in ref.items():
            mm, seen, d = raster_normals(c, m.shape[::-1], v, t, nv, exterior_only=True)
            b = angle(mm, n)
            P, V = turns(mm, on & seen, c.scale * span * 0.024)
            ok = (seen & on)[roi]
            nrm = float(np.median(b[roi][ok]))
            ext = 100 * np.count_nonzero(((P - R > 10) & V)[roi]) / A[roi].sum()
            lost = (
                100
                * np.count_nonzero((((R - P > 10) & V) | (A & ~V))[roi])
                / A[roi].sum()
            )
            cov = 100 * ((seen ^ m)[roi]).mean()
            result.append(f"{nrm:.1f} {ext:.1f} {lost:.1f} {cov:.1f}")
        print(
            f"STEP {index:2} {op:10} {' | '.join(result)} {monotonic() - start:.0f}",
            flush=True,
        )

    print(
        "Views",
        list(ref),
        "area",
        args.area,
        "columns are median degrees, extra %, lost or missing %, silhouette XOR %",
    )

    class Trace:
        def __iter__(self):
            for i, (op, params) in enumerate(recipe["steps"]):
                yield op, params
                # The observer reads arrays at iteration boundaries and never alters the fit.
                g = sys._getframe(1).f_locals
                if op not in ["sleeve", "snapshot", "clearance", "base"]:
                    measure(i, op, g["v"], g["t"], g["count"], g["exterior"])

    v, t, count, initial = neutral(
        Path("sources") / s.name, s.path, s.cal, images, debug=False
    )
    measure(-1, "support", v, t, count, False)
    v, t, count, log, exterior = reconstruct(
        v, t, count, images, span, Trace(), used=10
    )
    vm, tm = from_viewer(s, parent)
    print(
        "geometry",
        len(vm),
        len(v),
        np.array_equal(t, tm),
        np.abs(vm - v).max(),
        flush=True,
    )
    if not np.array_equal(t, tm) or np.abs(vm - v).max() > 1.0e-5 * span:
        raise ValueError("Replay diverged from export")


if __name__ == "__main__":
    pr = argparse.ArgumentParser(description=__doc__)
    pr.add_argument("person", type=name)
    pr.add_argument("--seed", type=int, default=137)
    pr.add_argument("--tag", type=name, required=True)
    pr.add_argument("--area", default="all")
    pr.add_argument(
        "--views", nargs="+", default=["front", "left45", "left", "left135"]
    )
    main(pr.parse_args())
