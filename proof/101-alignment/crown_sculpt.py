"""A common, editable crown and gingiva shape for all performances."""

import argparse
from time import monotonic
import numpy as np
from tooth_address import locked
from cache100 import valid
from archive101 import CACHE
from target import read, write, HOME, SUBJECT, digest
from registered import performance
from harness.dental_surface import Arch, Target, fit, Protected
from inspection.crown_address import name
from inspection.records import checksum
from installed import prepare
from articulation100 import arrangements
from perform import setup, change
from inspect_master import bpy, open_file
from canthus100 import shape
from master import AXES, axes, write_coords


def samples(master, p, recipe, extra=True):
    keys, _, base, _, _ = setup(HOME / master, p.level)
    ix = p.source_indices
    shift = p.neutral - base[ix]
    if np.max(np.ptp(shift, axis=0)) > 0.003:
        raise ValueError("Check evaluated neutral")
    clips = arrangements([k.name for k in keys], recipe, extra=extra)
    return {k: change(keys, controls)[ix] + shift for k, controls in clips}


def prepared(master, slots):
    receipt, cases = locked(slots)
    if receipt["split"] != "fit":
        raise ValueError("Wrong camera split")
    recipe = read(HOME / master / "recipes.json")
    poses = dict(performance(master, list(recipe["actions"]), 0))
    arc = Arch.from_open(poses["aa"])
    if receipt["prior"] != master or receipt["prior_sha"] != poses["aa"].sha:
        raise ValueError("Incorrect prior")
    return recipe, poses, arc, cases


def install(src, out, cfg, recipe, arc, poses, d, info, start):
    body, _ = open_file(src)
    obj = bpy.data.objects["Teeth"]
    m = obj.data
    base = shape(m.vertices)
    p = base @ AXES * 1000
    if (
        m.shape_keys
        or p.shape != arc.rest.shape
        or np.max(np.ptp(p - arc.rest, axis=0)) > 0.003
    ):
        raise ValueError("Check authored arch order and rest coordinates")
    # Keep a reversible identity layer on the existing mesh. It has no
    # dependency on the jaw channel, pose, shot, light, or expression.
    obj.shape_key_add(name="Basis", from_mix=False)
    layer = obj.shape_key_add(name="Fitted crowns and gums", from_mix=False)
    write_coords(layer.data, base + axes(0.001 * d))
    layer.value = 1.0
    m.shape_keys.update_tag()
    m.update()
    bpy.context.view_layer.update()
    out.mkdir()
    bpy.context.preferences.filepaths.save_version = 0
    file = out / SUBJECT.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    sha = digest(file)
    write(out / "master.json", dict(sha256=sha, status="awaiting rig checks"))
    write(out / "recipes.json", dict(recipe, master=out.name))
    guards = Protected(arc, poses["aa"])
    checks = {}
    try:
        for k, r in performance(out.name, list(poses), 0):
            q = poses[k]
            if not np.array_equal(
                r.source_indices, q.source_indices
            ) or not np.array_equal(r.tri, q.tri):
                raise ValueError("Topology changed")
            expected = arc.deform(q, d)
            err = np.max(abs(expected - r.action))
            if k == "aa":
                rest = q.neutral.copy()
                rest[arc.idx] += d
                err = max(err, np.max(abs(rest - r.neutral)))
            n = len(guards.collisions(r.action))
            checks[k] = dict(error_mm=float(err), collisions=n)
    finally:
        guards.close()
    info.update(checks=checks, seconds=round(monotonic() - start, 2))
    if any(v["collisions"] or v["error_mm"] > 0.003 for v in checks.values()):
        write(out / "failure.json", info)
        raise ValueError(checks)
    write(out / "master.json", dict(cfg, sha256=sha, dental_surface=info))
    print(
        out.name,
        "seconds",
        info["seconds"],
        "peak reload",
        max(v["error_mm"] for v in checks.values()),
    )


def run(
    master,
    label,
    slots="slots1",
    outline=0.36,
    span=0.0,
    radius=3.8,
    n=4,
    regularity=0.42,
    limit=0.40,
):
    start = monotonic()
    cfg, src, out = prepare(master, label, "dental_surface")
    recipe, poses, arc, cases = prepared(master, slots)
    targets = [
        t
        for s, g, ids, e in cases.values()
        if (t := Target.gather(s, g, ids, e, outline=outline, span=span))
    ]
    states = dict(rest=poses["aa"].neutral, **{k: p.action for k, p in poses.items()})
    opts = dict(radius=radius, regularity=regularity, n=n, limit=limit)
    d, history = fit(arc, poses, targets, states, verbose=True, **opts)
    print("first fit", round(monotonic() - start, 2))
    clips = samples(master, poses["aa"], recipe)
    guard = Protected(arc, poses["aa"])
    try:
        misses, _ = guard.cuts(clips, d)
    finally:
        guard.close()
    first = history
    collision_passes = [misses]
    if misses:
        print("additional contact states", misses)
        # Refit with just the affected pose bounds, then verify every pose.
        for _ in range(5):
            states.update({k: clips[k] for k in misses})
            d, history = fit(arc, poses, targets, states, verbose=True, **opts)
            guard = Protected(arc, poses["aa"])
            try:
                misses, _ = guard.cuts(clips, d)
            finally:
                guard.close()
            collision_passes.append(misses)
            if not misses:
                break
        else:
            raise ValueError("Did not clear motion")
    per = {}
    for i in np.setdiff1d(np.unique(arc.slots), [0]):
        index = np.unique(arc.tri[arc.slots == i])
        p = arc.rest[index]
        q = p + d[index]
        per[name(i)] = dict(
            delta_mm=d[index].mean(0).tolist(),
            span_before=np.ptp(p, axis=0).tolist(),
            span_after=np.ptp(q, axis=0).tolist(),
            peak_mm=float(np.linalg.norm(d[index], axis=1).max()),
        )
    info = dict(
        parent=master,
        prior=cfg["sha256"],
        slots=slots,
        slot_file=checksum(CACHE / valid(slots) / "slots.json"),
        outline=outline,
        span=span,
        opts=opts,
        first=first,
        contact_passes=collision_passes,
        history=history,
        teeth=per,
        contact_frames=list(states),
        tested=len(clips),
    )
    install(src, out, cfg, recipe, arc, poses, d, info, start)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--slots", default="slots1")
    cli.add_argument("--outline", type=float, default=0.36)
    cli.add_argument("--span", type=float, default=0.0)
    cli.add_argument("--radius", type=float, default=3.8)
    cli.add_argument("--regularity", type=float, default=0.42)
    cli.add_argument("--limit", type=float, default=0.40)
    cli.add_argument("--n", type=int, default=4)
    run(**vars(cli.parse_args()))
