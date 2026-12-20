"""Run a controlled surface experiment from a checked, stored ten-view mesh.

Keep the sensor card, the base and every check. This writes an isolated
candidate. It cannot change a viewer pointer or call capture services.
"""

from argparse import ArgumentParser
import os
import json
import sys
from time import monotonic
import numpy as np
from assessment import name, CACHE_ROOT, verify_mesh, require
from make_heads import HERE


def run(person, seed, base, tag, operations, *, debug=True):
    started = monotonic()
    root = CACHE_ROOT / "sheets" / name(person) / f"{seed}-clean"
    os.environ["THRUM_MERGE_CACHE"] = str(root)
    os.environ["THRUM_MERGE_REPORT"] = str(root / "verified")
    sys.path[:0] = [str(HERE), str(HERE.parent / "78-depth"), str(CACHE_ROOT / "deps")]
    from run_pair import inputs, CACHE, save
    from neutral_shape import from_viewer, write, note
    from finish import close, inspect_geometry
    from sky import light_neutral
    from clay.neutral_export import write as export
    from make_heads import surface_plates
    from depth.shell.turns import resolve, limit, bends
    from depth.shell.safety import safe
    from depth.shell.boundary import loop
    from depth.shell.base_disk import detach
    from scipy.spatial import cKDTree
    from base import ramp
    import cv2
    import rim_transport
    import patch_fit
    import edge_limits
    import variational
    import terminal_envelope
    import front_relief
    import relief_field

    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    require(CACHE == root, "Wrong source")
    dest = CACHE / name(tag) / "sculpt"
    require(not dest.exists(), "Use a fresh candidate name")
    origin = CACHE / name(base) / "sculpt"
    stamp, parent = verify_mesh(CACHE, origin, person, seed, 10)
    spec = stamp["recipe"]["refinement"]
    s = inputs(person)
    images = surface_plates(s, stamp["calibration"], stamp["recipe"])
    span = s.fixture.span
    history = []
    steps = list(operations)
    storage = None
    if steps and steps[-1][0] == "preserve":
        storage = dict(steps.pop()[1])
        require(bool(steps) and not any(k in ("remesh", "attachment") for k, _ in steps),
                "A locked export requires motion on the original triangulation")
    if steps and steps[0][0] == "remesh":
        from material_sculpt import apply, support_count
        from shape_check import with_tone
        from make_heads import signature
        from assessment import sha

        cfg = dict(steps.pop(0)[1])
        archive = CACHE / name(cfg.pop("archive")) / "solid2.npz"
        expect = cfg.pop("hash")
        require(sha(archive) == expect, "Changed coarse support")
        with np.load(archive, allow_pickle=False) as data:
            require(
                data["signature"] == signature()
                and data["cal"] == stamp["calibration"]
                and data["span"] == span
                and support_count(stamp["recipe"]["steps"], spec) == 19,
                "Unrelated solver or calibration",
            )
            coarse = data["v"], data["t"]
            v, t = data["p"].astype(float), data["tri"]
        images = with_tone(s, images)
        p, work = edge_limits.preserve(coarse, v, t, images, span, **cfg)
        history.append(dict(step="remesh", source=expect, measurement=work))
        v, t, work = apply(p, t, images, span, False, spec)
        history.extend(work)
    else:
        v, t = from_viewer(s, parent)
        v, t = detach(v, t, parent["baseDisk"])
    boundary = loop(t, len(v))
    pinned = v[boundary].copy()
    locator = cKDTree(pinned)
    log = history
    methods = {
        "limits": edge_limits.recover,
        "attachment": terminal_envelope.move,
        "solve": variational.refine,
        "curves": rim_transport.recover,
        "patch": patch_fit.recover,
        "field": relief_field.recover,
        "detail": front_relief.integrate,
    }
    frozen = ramp(0.0, spec["attachment"], locator.query(v)[0] / span)

    def advance(step, dx, stats, bend, relative=False):
        if bend and relative:
            from relative_limit import limit as local_limit

            dx, stats["limited"] = local_limit(
                v, t, dx, angle=bend, spread=5, fixed=~np.any(dx, axis=1)
            )
        elif bend:
            dx, stats["limited"] = limit(v, t, dx, angle=bend, spread=5)
        if step == "attachment":
            out, check = safe(v, t, dx)
            require(
                np.array_equal(out[~np.any(dx, axis=1)], v[~np.any(dx, axis=1)]),
                "Changed skin outside attachment",
            )
        else:
            out, check = safe(v, t, frozen[:, None] * dx)
            require(np.array_equal(out[boundary], pinned), "Moved base")
        movement = np.linalg.norm(out - v, axis=1)
        log.append(
            dict(
                step=step,
                measurement=stats,
                protection=check,
                after=int((bends(out, t) < 0).sum()),
                moveMm=np.percentile(movement, [50, 95, 100]).tolist(),
            )
        )
        if debug:
            print(
                step,
                log[-1]["after"],
                np.round(log[-1]["moveMm"], 4),
                round(monotonic() - started, 1),
                flush=True,
            )
        return out

    for op, params in steps:
        opts = dict(params)
        amplitude = opts.pop("amplitude", 1.0)
        if op in ("patch", "curves"):
            amplitude *= opts.pop("gain", 1.0)
        angle = opts.pop("max_bend", opts.pop("bend", 74))
        relative = opts.pop("relative", False)
        protect = opts.pop("protect_edges", None)
        bounds = opts.pop("ray_bounds", None)
        if op == "proposal":
            from assessment import read, sha
            from trial_audit import require_same

            source = CACHE / name(opts.pop("tag")) / "sculpt"
            candidate = read(source / "card.json")
            require_same(parent, candidate)
            require(
                not opts
                and sha(source / "head.glb") == candidate["neutralGlb"]["sha256"]
                and candidate["experiment"]["source"] == parent["key"]
                and candidate["experiment"]["base"] == base
                and len(log) == 0,
                "Unrelated or modified proposal",
            )
            p, triangles = from_viewer(s, candidate)
            p, triangles = detach(p, triangles, candidate["baseDisk"])
            require(
                p.shape == v.shape
                and np.array_equal(triangles, t)
                and np.max(np.abs(p[boundary] - pinned)) < 1.0e-5 * span,
                "Changed topology or attachment",
            )
            dx, metrics = p - v, dict(proposal=candidate["neutralGlb"]["sha256"])
        else:
            dx, metrics = methods[op](v, t, images, span, **opts)
        dx = amplitude * dx
        if protect is not None:
            from projected_bounds import protect as bound

            dx, metrics["bounds"] = bound(v, t, dx, images, span, **protect)
        if bounds is not None:
            from preserve_hits import protect as hold

            dx, metrics["witnesses"] = hold(v, t, dx, images, span, **bounds)
            if debug:
                for item in metrics["witnesses"]["iterations"]:
                    print(
                        "Visibility",
                        item["fixed"],
                        item["new"],
                        [
                            sum(o[k] for o in item["views"].values())
                            for k in ("lost", "added", "spill", "withdrawn")
                        ],
                        flush=True,
                    )
        v = advance(op, dx, metrics, angle, relative)
        if op == "attachment":
            pinned = v[boundary].copy()
            frozen = ramp(0.0, spec["attachment"], cKDTree(pinned).query(v)[0] / span)
    guard = spec["safety"]
    for _ in range(guard["passes"]):
        dx, stats = resolve(v, t, **guard["options"])
        if not stats["affected"]:
            break
        v = advance("turns", dx, stats, 0.0)
    require(not np.any(bends(v, t) < 0.0), "Folded surface")
    if storage is not None:
        from locked_export import close_locked

        z, f, log = close_locked(s, parent, v, t, images, log, **storage)
    else:
        z, f, log = close(v, t, span, spec, log)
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
    card["experiment"] = dict(base=base, source=parent["key"], operations=operations)
    v, t = from_viewer(s, card)
    geometry = inspect_geometry(v, t, card["baseDisk"], span)
    require(
        not any(a["reversals"] for k, a in geometry.items() if k != "span"),
        "Reversal after storage",
    )
    save(dest / "geometry.json", geometry)
    card["neutralGlb"] = export(
        dest / "head.glb", v, t, key=card["key"], sheet=card["sheet"], attachment=False
    )
    light_neutral(card, v, t, span)
    save(dest / "card.json", card)
    note(s, images, card, dest / "search.json")
    print("Elapsed", round(monotonic() - started, 1), card["key"], flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("case", type=name)
    cli.add_argument("base", type=name)
    cli.add_argument("tag", type=name)
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--steps", type=json.loads, required=True)
    parsed = cli.parse_args()
    run(parsed.case, parsed.seed, parsed.base, parsed.tag, parsed.steps)
