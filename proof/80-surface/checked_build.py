"""Build the frozen sculpt and validate the removable closure independently.

The sensor solve and its source fingerprint stay unchanged. A collision of the
inferred disk triggers a recorded reclosure of that exact open mesh. Retain the
rejected payload, verify the open skin, and run every original export check.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import make_heads as original
from make_heads import ROOT, HERE, CACHE_ROOT, name, stages, stamp_build, fingerprint


def closure_key():
    return fingerprint([Path(__file__).resolve(), HERE / "condition_edges.py"])


def close_again(v, t, plate, span):
    """Retry only the inferred triangles. A defect in the skin is fatal."""
    import numpy as np
    from swept import contacts
    from depth.shell.base_disk import detach
    from depth.shell.safety import storage_clearance
    from clay.neutral_export import verify
    from condition_edges import rounded

    x, f = detach(v, t, plate)
    verify(x, f, attachment=True)
    margin = storage_clearance(x)
    if contacts([x], f, [[0, 0]], margin=margin)[0].any():
        raise ValueError("The open surface has insufficient storage clearance")
    from depth.shell.turns import bends

    attempts = []
    for radius in (0.022, 0.044, 0.088):
        for attenuation in (1.0, 0.5, 0.25, 0.125):
            p, r, disk = rounded(x, f, span, radius=radius, attenuation=attenuation)
            raw, tri = detach(p, r, disk)
            if not (np.array_equal(raw, x) and np.array_equal(tri, f)):
                raise ValueError("The attachment repair moved the measured skin")
            hits = int(contacts([p], r, [[0, 0]], margin=storage_clearance(p))[0].sum())
            # Test the inferred disk independently of existing skin curvature.
            reverse = int(np.sum(bends(p, r)[len(f) :] < 0))
            attempts.append(
                dict(
                    radius=radius,
                    attenuation=attenuation,
                    hits=hits,
                    reversedFaces=reverse,
                )
            )
            if not hits and not reverse:
                return p, r, disk, attempts
    raise ValueError("Could not close the opening without an intersection")


def stage(s, recipe, tag, cal, images, count, args):
    from run_pair import CACHE, read, save
    from clay.neutral import neutral
    from clay.sculpt import reconstruct
    from neutral_shape import write, from_viewer, note
    import numpy as np

    folder = CACHE / tag / "sculpt"
    stamp = stamp_build(s, recipe, cal, count)
    receipt = folder / "complete.json"
    if receipt.exists():
        if read(receipt) != stamp:
            raise ValueError("Changed inputs or code. Use a new tag")
        card = read(folder / "card.json")
        verify_closure(folder, card)
        if args.resume:
            return original.build(s, recipe, tag, cal, images, count, args)
        raise ValueError("Use --resume or supply a fresh tag")
    span = s.fixture.span
    v, t, n, initial = neutral(
        ROOT / "sources" / s.name, s.path, s.cal, images[:count], debug=True
    )
    v, t, n, log, exterior = reconstruct(
        v, t, n, images, span, recipe["steps"], used=count, debug=True
    )
    correction = None
    try:
        card = write(
            s,
            folder,
            images,
            v,
            t,
            n,
            [initial, *log],
            exterior=exterior,
            calibration=cal,
        )
    except ValueError as exc:
        failure = re.fullmatch(r"Export intersects on (\d+) triangles", str(exc))
        if not failure or log[-1].get("step") != "base" or len(v) != n:
            raise
        # Recover exact serialized coordinates from the initial export.
        from checkpoint import export
        from depth.shell.surface import normals
        from depth.shell.base_disk import detach

        camera = images[0].camera
        code = np.uint8(
            np.clip(
                np.rint(normals(v, t) @ camera.R.T * [-127.5, 127.5, 127.5] + 127.5),
                0,
                255,
            )
        )
        prior = export((camera.project(v), t, code))
        prior.update(sheet=s.raw["inputs"]["sheet"], cameras={"front": camera.record()})
        v, t = from_viewer(s, prior)
        plate = log[-1]["disk"]
        x, f = detach(v, t, plate)
        v, t, disk, attempts = close_again(v, t, plate, span)
        correction = dict(
            source=closure_key(),
            rejected=prior["key"],
            contacts=int(failure[1]),
            original=plate,
            openVertices=len(x),
            openFaces=len(f),
            attempts=attempts,
        )
        log.append(dict(step="base", disk=disk, reclosure=correction))
        card = write(
            s,
            folder,
            images,
            v,
            t,
            len(v),
            [initial, *log],
            exterior=exterior,
            calibration=cal,
        )
        copy, faces = from_viewer(s, card)
        out, indices = detach(copy, faces, disk)
        delta = float(np.max(np.abs(out - x)))
        if not np.array_equal(f, indices) or delta > 1e-5 * span:
            raise ValueError("The re-export moved the original skin")
        correction.update(replacement=card["key"], storageDriftMm=delta)
        save(folder / "closure.json", correction)
        card["closure"] = correction
        print("Replaced inferred disk", correction, flush=True)
    # Solver keys identify the unchanged capture-to-skin recipe.
    # Record the optional post-export closure separately and verify both.
    solver = sha256(
        json.dumps([stamp["recipeSource"], recipe], sort_keys=True).encode()
    ).hexdigest()[:16]
    text = "The full sheet establishes cameras, starting shape and neck opening. "
    if count == len(images):
        text += "All views contribute to this surface."
    else:
        text += f"{count} of {len(images)} views drive the surface fit. Other angles show predictions."
    if correction:
        text += " A rounded base replaces a self-intersecting inferred cap."
    card.update(
        used=[e.name for e in images[:count]],
        stage=count,
        solver=recipe["method"],
        solverKey=solver,
        title=f"{count} of {len(images)} views",
        description=text,
    )
    v, t = from_viewer(s, card)
    note(s, images, card, folder / "search.json")
    save(folder / "card.json", card)
    save(receipt, stamp)
    return original.build(
        s,
        recipe,
        tag,
        cal,
        images,
        count,
        SimpleNamespace(**{**vars(args), "resume": True}),
    )


def verify_closure(folder, card):
    path = folder / "closure.json"
    if "closure" not in card and not path.exists():
        return
    record = json.loads(path.read_text())
    if (
        record != card.get("closure")
        or record["source"] != closure_key()
        or record["replacement"] != card["key"]
        or record["contacts"] <= 0
        or record["attempts"][-1]["hits"]
        or record["openFaces"] != card["baseDisk"]["triangles"]
        or record["openVertices"] != card["baseDisk"]["vertices"]
    ):
        raise ValueError("Inconsistent inferred closure")


def run(args):
    import cv2
    from third import ORDER
    from shape_check import with_tone

    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    recipe = json.loads(args.recipe.read_text())
    if tuple(recipe["ordering"]) != ORDER:
        raise ValueError("Camera ordering changed")
    s = original.prepare(args.people[0], args)
    cal = original.calibrate(s, recipe["fit"], fresh=args.recalibrate)
    images = original.surface_plates(s, cal, recipe)
    if any(op == "recess" for op, _ in recipe["steps"]):
        images = with_tone(s, images)
    if tuple(e.name for e in images) != ORDER:
        raise ValueError("Wrong sensor sequence")
    series = []
    for i in args.stages:
        card = stage(s, recipe, f"{args.tag}-{i:02d}", cal, images, i, args)
        if series and series[-1]["stage"] + 1 == i:
            from contribution import measure

            card["changes"] = measure(s, series[-1], card)
        else:
            card.pop("changes", None)
        series.append(card)
        if args.show:
            original.publish_series(s, series, args.stages[-1])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("people", nargs="+", type=name)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--review")
    parser.add_argument("--recipe", type=Path, default=HERE / "recipe.json")
    parser.add_argument("--tag", type=name, required=True)
    parser.add_argument("--stages", type=stages, default=[10])
    for key in ("worker", "resume", "export-all", "recalibrate", "show"):
        parser.add_argument("--" + key, action="store_true")
    args = parser.parse_args()
    args.quick = False
    if args.worker:
        return run(args)
    if args.review and len(args.people) != 1:
        parser.error("Use --review with one subject")
    for person in args.people:
        directory = CACHE_ROOT / "sheets" / person / f"{args.seed}-clean"
        paths = [HERE, ROOT / "proof/78-depth", CACHE_ROOT / "deps"]
        env = dict(
            os.environ,
            THRUM_MERGE_CACHE=str(directory),
            THRUM_MERGE_REPORT=str(directory / "verified"),
            THRUM_OFFLINE="1",
            MPLCONFIGDIR=str(ROOT / ".cache/mpl"),
            PYTHONPATH=os.pathsep.join(map(str, paths)),
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            PYTHONHASHSEED="0",
        )
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            person,
            "--worker",
            "--recipe",
            str(args.recipe),
            "--tag",
            args.tag,
            "--seed",
            str(args.seed),
            "--stages",
            ",".join(map(str, args.stages)),
        ]
        for key in ("resume", "export-all", "recalibrate", "show"):
            if getattr(args, key.replace("-", "_")):
                cmd.append("--" + key)
        if args.review:
            cmd.extend(["--review", args.review])
        subprocess.run(cmd, check=True, env=env, cwd=ROOT)


if __name__ == "__main__":
    main()
