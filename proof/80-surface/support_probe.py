"""Reproduce the two remeshes of a checked build and measure lost edges.

The saved supports never enter the viewer. This diagnostics-only CLI writes
both reduced-grid measurements across all cameras and native foreground
crossings. Saving an intermediate uses an exclusive file, never overwriting
a previous run. Comparisons rerender the same reference samples throughout.
"""

from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path
import sys
import cv2
import numpy as np
from assessment import name, sha, require, verify_mesh, CACHE_ROOT, ROOT, HERE
from make_heads import signature, surface_plates


def capture(dest, s, images, recipe):
    from depth.shell import solid
    from material_sculpt import seed

    dest.mkdir(exist_ok=False)
    parts = []

    def enter(frame, event, arg):
        if event != "call" or frame.f_code != solid.remesh.__code__:
            return None

        def end(f, event, arg):
            if event != "return" or arg is None:
                return end
            vals = f.f_locals
            p, tri, _ = arg
            k = len(parts) + 1
            path = dest / f"solid{k}.npz"
            with path.open("xb") as file:
                np.savez(
                    file,
                    v=vals["v"],
                    t=vals["t"],
                    p=p,
                    tri=tri,
                    span=s.fixture.span,
                    signature=signature(),
                    cal=recipe["calibration"],
                )
            print("Archived", path, sha(path), flush=True)
            parts.append((len(p), len(tri)))
            return None

        return end

    old = sys.gettrace()
    try:
        sys.settrace(enter)
        spec = recipe["recipe"]
        v, t, exterior, _ = seed(
            ROOT / "sources" / s.name, s, images, spec, spec["refinement"]
        )
    finally:
        sys.settrace(old)
    require(
        parts and parts[-1] == (len(v), len(t)) and not exterior, "Unexpected support"
    )


def report(images, span, p, tri):
    from depth.shell.match import raster_normals
    from depth.shell.outline import constraints
    from depth.shell.surface import normals
    from depth.inspection import angle

    n = normals(p, tri)
    for e in images:
        c, m, _, z, ref, valid, _ = constraints(e, span * 0.0065)
        sample, hit, d = raster_normals(c, m.shape[::-1], p, tri, n, exterior_only=True)
        measured = m & (valid > 0.55)
        overlap = measured & hit
        a = angle(ref, sample)
        yield dict(
            view=e.name,
            total=int(measured.sum()),
            missing=int((measured & ~hit).sum()),
            outside=int((hit & ~m).sum()),
            within=int((overlap & (abs(z - d) < 2.896)).sum()),
            normals=int((overlap & (a < 10.0)).sum()),
            crossed=int((overlap & (abs(z - d) > 0.2 * span)).sum()),
            median=float(np.median(a[overlap])) if overlap.any() else None,
        )


def write_csv(path, rows):
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    root = CACHE_ROOT / "sheets" / args.case / f"{args.seed}-clean"
    os.environ["THRUM_MERGE_CACHE"] = str(root)
    os.environ["THRUM_MERGE_REPORT"] = str(root / "verified")
    sys.path[:0] = [str(HERE), str(HERE.parent / "78-depth"), str(CACHE_ROOT / "deps")]
    from run_pair import inputs, CACHE
    from shape_check import with_tone
    from trace_steps import observer
    from edge_limits import preserve
    from finish import recipe_and_key
    from material_sculpt import support_count

    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    require(CACHE == root, "Wrong observation")
    folder = root / args.base / "sculpt"
    stamp, card = verify_mesh(root, folder, args.case, args.seed, 10)
    r = stamp["recipe"]
    spec = r["refinement"]
    recipe = {k: v for k, v in r.items() if k != "refinement"}
    _, current, key = recipe_and_key(
        {"recipe": recipe, "recipeSource": signature()}, spec
    )
    require(
        current == stamp["recipeSource"] and key == card["solverKey"],
        "Use the original recipe revision",
    )
    k = support_count(recipe["steps"], spec)
    count = sum(op[0] == "solid" for op in recipe["steps"][:k])
    s = inputs(args.case)
    images = surface_plates(s, stamp["calibration"], r)
    span = s.fixture.span
    dest = CACHE / args.archive
    if not args.reuse:
        capture(dest, s, with_tone(s, images), stamp)
    check = observer(
        folder, CACHE, s.name, card, args.views or [e.name for e in images], span
    )
    records, edges = [], []

    def measure(i, step, op, p, tri):
        records.extend(
            dict(solid=i, step=step, op=op, **entry)
            for entry in report(images, span, p, tri)
        )
        edges.extend(dict(solid=i, **entry) for entry in check(step, op, p, tri))

    for i in range(1, count + 1):
        path = dest / f"solid{i}.npz"
        print(i, sha(path), flush=True)
        with np.load(path, allow_pickle=False) as data:
            require(
                data["signature"] == signature()
                and data["cal"] == stamp["calibration"]
                and data["span"] == span,
                "Unrelated support",
            )
            v, t, p, tri = [data[j] for j in ("v", "t", "p", "tri")]
        p = p.astype(float)
        measure(i, -1, "before", v, t)
        measure(i, 0, "remesh", p, tri)
        for turn in range(1, args.iterations + 1):
            p, work = preserve((v, t), p, tri, images, span, **args.options)
            print(i, turn, work[0]["move"], flush=True)
            measure(i, turn, "guarded", p, tri)
    write_csv(args.out.with_suffix(".csv"), records)
    write_csv(args.out.with_name(args.out.stem + "-edges.csv"), edges)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("case", type=name)
    cli.add_argument("base", type=name)
    cli.add_argument("archive", type=name)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--reuse", action="store_true")
    cli.add_argument("--views", nargs="+", type=name)
    cli.add_argument("--iterations", type=int, default=2)
    cli.add_argument("--options", type=json.loads, default={})
    cli.add_argument("--seed", type=int, default=137)
    run(cli.parse_args())
