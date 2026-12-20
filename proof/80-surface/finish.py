"""Refine a verified ten-view export without replacing its input or calibration.

Use heads.py for a new subject. This command handles a cached parent and
performs all checks on the final, reloaded GLB before it can enter the viewer.
"""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from assessment import evaluate, verify_mesh
from make_heads import CACHE_ROOT, HERE, ROOT, name, signature, fingerprint, stamp_build


def recipe_and_key(stamp, spec):
    files = [
        HERE / (p + ".py")
        for p in ("finish", "condition_edges", "transverse", "front_relief")
    ]
    if "support" in spec:
        files += [
            HERE / (p + ".py")
            for p in (
                "material_sculpt",
                "material_fit",
                "bundle",
                "layers",
                "project_width",
                "relief_field",
                "transport",
                "visibility_fit",
                "turn_fit",
            )
        ]
    source = sha256(
        json.dumps([stamp["recipeSource"], fingerprint(files)]).encode()
    ).hexdigest()
    recipe = {**stamp["recipe"], "refinement": spec}
    key = sha256(json.dumps([source, recipe], sort_keys=True).encode()).hexdigest()[:16]
    return recipe, source, key


def inspect_geometry(v, t, plate, span):
    """Count sign reversals on the exported mesh, including the closure."""
    import numpy as np
    from depth.shell.turns import bends
    from depth.shell.base_disk import detach
    from depth.shell.surface import normals
    from depth.shell.boundary import loop
    from clay.neutral_export import verify

    exterior, tri = detach(v, t, plate)
    verify(exterior, tri, attachment=True)
    rim = loop(tri, len(exterior))
    a = normals(v, t)[rim]
    b = normals(exterior, tri)[rim]

    def issues(cosines):
        worst = np.min(cosines)
        return dict(
            reversals=int(np.sum(cosines < 0)),
            maximumDegrees=float(np.degrees(np.arccos(np.clip(worst, -1, 1)))),
        )

    return dict(
        span=float(span),
        open=issues(bends(exterior, tri)),
        closed=issues(bends(v, t)),
        attachment=issues(np.sum(a * b, axis=1)),
    )


def refine(v, t, plate, images, span, spec):
    import numpy as np
    from base import ramp
    from scipy.spatial import cKDTree
    from depth.shell.base_disk import detach
    from depth.shell.boundary import loop
    from depth.shell.safety import safe
    from depth.shell.turns import bends
    import transverse
    import condition_edges
    import front_relief

    methods = {
        "transverse": transverse.refine,
        "detail": front_relief.integrate,
        "round": condition_edges.soften,
        "condition": condition_edges.flow,
    }
    v, t = detach(v, t, plate)
    boundary = loop(t, len(v))
    pinned = v[boundary].copy()
    log = []
    for step, parameters in spec["passes"]:
        before = bends(v, t)
        dx, metrics = methods[step](v, t, images, span, **parameters)
        if dx.shape != v.shape or not np.isfinite(dx).all():
            raise ValueError(f"Invalid update in {step}")
        clearance = cKDTree(pinned).query(v)[0]
        dx = dx * ramp(0.0, spec["attachment"], clearance / span)[:, None]
        out, check = safe(v, t, dx)
        if not np.array_equal(out[boundary], pinned):
            raise ValueError("Attachment moved")
        after = bends(out, t)
        movement = np.linalg.norm(out - v, axis=1)
        log.append(
            dict(
                step=step,
                measurement=metrics,
                protection=check,
                before=int(np.sum(before < 0)),
                after=int(np.sum(after < 0)),
                moveMm=np.percentile(movement, [50, 95, 100]).tolist(),
            )
        )
        print(
            step,
            log[-1]["before"],
            log[-1]["after"],
            "reversals, moves",
            log[-1]["moveMm"],
            flush=True,
        )
        v = out
    return close(v, t, span, spec, log)


def close(v, t, span, spec, log):
    import numpy as np
    from depth.shell.base_disk import detach
    from depth.shell.safety import storage_clearance
    from depth.shell.turns import bends
    from swept import contacts
    import condition_edges

    # The base is deliberately counted as inferred. Every original skin
    # sample, including the attachment rim, stays available after removal.
    attempts = []
    for attenuation in (1.0, 0.5, 0.25, 0.125):
        z, f, record = condition_edges.rounded(
            v, t, span, attenuation=attenuation, **spec["closure"]
        )
        x, y = detach(z, f, record)
        if not (np.array_equal(v, x) and np.array_equal(y, t)):
            raise ValueError("Rounded closure changed the sculpt")
        contact = contacts([z], f, [[0, 0]], margin=storage_clearance(z))[0]
        if (
            contact.any()
            and contacts([x], y, [[0, 0]], margin=storage_clearance(x))[0].any()
        ):
            raise ValueError("Insufficient clearance in the measured skin")
        reversed_edges = int(np.sum(bends(z, f) < 0))
        attempts.append(
            dict(
                attenuation=attenuation,
                contacts=int(contact.sum()),
                reversedFaces=reversed_edges,
            )
        )
        if not contact.any() and not reversed_edges:
            if len(attempts) > 1:
                record["contractionTrials"] = attempts
            log.append(dict(step="base", disk=record))
            return z, f, log
    raise ValueError(f"No valid inferred disk before storage {attempts}")


def fit(s, dest, parent, images, spec, key, recipe):
    from run_pair import save
    from neutral_shape import from_viewer, write, note
    from sky import light_neutral
    from clay.neutral_export import write as export

    span = s.fixture.span
    v, t = from_viewer(s, parent)
    earlier = inspect_geometry(v, t, parent["baseDisk"], span)
    if "support" in spec:
        from material_sculpt import rebuild

        v, t, track = rebuild(ROOT / "sources" / s.name, s, images, recipe, spec)
        z, f, log = close(v, t, span, spec, track)
        description = "Same ten cameras. Rebuilt from the shared coarse shape with detail matched across views."
    else:
        z, f, log = refine(v, t, parent["baseDisk"], images, span, spec)
        description = "Ten views, same cameras. Compare the surface before and after the final shape correction."
    card = write(
        s,
        dest,
        images,
        z,
        f,
        len(z),
        log,
        exterior=True,
        calibration=parent["calibration"],
    )
    card.update(
        solver=parent["solver"] + " · Refined",
        solverKey=key,
        refined=True,
        parentKey=parent["key"],
        parentSolver=parent["solverKey"],
        title="Refined",
        description=description,
    )
    v, t = from_viewer(s, card)
    geometry = inspect_geometry(v, t, card["baseDisk"], span)
    card["geometry"] = dict(before=earlier, after=geometry)
    print("Reloaded geometry", card["geometry"], flush=True)
    save(dest / "geometry.json", card["geometry"])
    note(s, images, card, dest / "search.json")
    light_neutral(card, v, t, span)
    card["neutralGlb"] = export(
        dest / "head.glb", v, t, key=card["key"], sheet=card["sheet"], attachment=False
    )
    save(dest / "card.json", card)
    return card


def publish(s, parent, card):
    from run_pair import read, save
    from publish_step import WEB
    from contribution import measure
    from neutral_shape import from_viewer

    if (
        not card.get("refined")
        or card["parentKey"] != parent["key"]
        or card["parentSolver"] != parent["solverKey"]
    ):
        raise ValueError("Unrelated refinement")
    if any(
        v["reversals"]
        for name, v in card["geometry"]["after"].items()
        if name != "span"
    ):
        raise ValueError("Mesh still has normal reversals")
    for mesh in (parent, card):
        from_viewer(s, mesh)
    diff = measure(s, parent, card, refinement=True)
    series = read(WEB / "work-steps.json")
    source = series["steps"][-1]
    if not all(
        source[k] == parent[k]
        for k in (
            "sheet",
            "key",
            "stage",
            "used",
            "solverKey",
            "neutralGlb",
            "range",
            "cameras",
        )
    ):
        raise ValueError("The current viewer uses another fit")
    # Separate pointer so a resumed timeline never overwrites the refinement.
    data = dict(
        sheet=card["sheet"],
        steps=[dict(card, changes=diff)],
        updated=datetime.now(timezone.utc).isoformat(),
    )
    dest = WEB / "refined.json"
    temp = dest.with_suffix(".tmp")
    save(temp, data)
    temp.replace(dest)
    print("Updated viewer", s.name, card["key"])


def worker(args):
    import cv2
    from run_pair import CACHE, read, save, inputs
    from shape_check import with_tone
    from native_shape import inspect

    started = time.monotonic()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    person = args.people[0]
    s = inputs(person)
    if s.target != "single" or s.old or s.close or s.variant != "clean":
        raise ValueError("Need one reviewed hairless capture")
    path = CACHE / (args.parent + "-10") / "sculpt"
    stamp, parent = verify_mesh(CACHE, path, person, args.seed, 10)
    if stamp["recipeSource"] != signature() or stamp != stamp_build(
        s, stamp["recipe"], stamp["calibration"], 10
    ):
        raise ValueError(
            "Parent fit must match the current code, inputs and calibration"
        )
    evaluate(person, args.seed, args.parent, [10])
    spec = read(args.recipe)
    recipe, revision, key = recipe_and_key(stamp, spec)
    stamp = dict(
        stamp,
        recipe=recipe,
        recipeSource=revision,
        parentKey=parent["key"],
        parentSolver=parent["solverKey"],
        parentGlb=parent["neutralGlb"]["sha256"],
    )
    tag = args.tag + "-10"
    dest = CACHE / tag / "sculpt"
    receipt = dest / "complete.json"
    if receipt.exists() and read(receipt) != stamp:
        raise ValueError("That tag belongs to another fit. Choose a different --tag")
    if not receipt.exists() or not args.resume:
        from make_heads import surface_plates
        images = with_tone(s, surface_plates(s, parent["calibration"], recipe))
        if [e.name for e in images] != parent["used"]:
            raise ValueError("Camera sequence differs from parent")
        fit(s, dest, parent, images, spec, key, recipe)
        save(receipt, stamp)
    card = inspect(s, tag, full=True, resume=args.resume, live=False)
    verify_mesh(CACHE, dest, person, args.seed, 10)
    evaluate(person, args.seed, args.tag, [10])
    if args.show:
        publish(s, parent, card)
    print(
        "Checked refinement",
        person,
        card["key"],
        "seconds",
        round(time.monotonic() - started, 1),
        dest,
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("people", nargs="+", type=name)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--recipe", type=Path, default=HERE / "finish.json")
    parser.add_argument("--parent", type=name, required=True)
    parser.add_argument("--tag", type=name, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.parent == args.tag:
        parser.error("Preserve the parent under its own tag")
    if args.worker:
        return worker(args)
    for person in args.people:
        directory = CACHE_ROOT / "sheets" / person / f"{args.seed}-clean"
        env = dict(
            os.environ,
            THRUM_MERGE_CACHE=str(directory),
            THRUM_MERGE_REPORT=str(directory / "verified"),
            THRUM_OFFLINE="1",
            MPLCONFIGDIR=str(ROOT / ".cache/mpl"),
            PYTHONPATH=os.pathsep.join(
                map(str, [HERE, ROOT / "proof/78-depth", CACHE_ROOT / "deps"])
            ),
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            PYTHONHASHSEED="0",
        )
        command = [
            sys.executable,
            "-u",
            str(HERE / "finish.py"),
            person,
            "--worker",
            "--parent",
            args.parent,
            "--tag",
            args.tag,
            "--recipe",
            str(args.recipe.resolve()),
            "--seed",
            str(args.seed),
        ]
        if args.show:
            command.append("--show")
        if args.resume:
            command.append("--resume")
        subprocess.run(command, check=True, env=env, cwd=ROOT)


if __name__ == "__main__":
    main()
