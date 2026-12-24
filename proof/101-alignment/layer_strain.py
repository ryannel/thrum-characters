"""Look for near-collapsed or flipped skin as a single layer is switched on."""

import argparse
from time import monotonic
import numpy as np
from archive101 import CACHE
from cache100 import valid
from target import write, digest, HOME
from resolution import Evaluator, bpy, SOURCE
from passage import sequence, FPS
from gaze_matrix import aim
from inspection.layer import measure


def faces(x):
    mesh = x.body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    q = np.empty((len(mesh.polygons), 4), np.int32)
    if len(mesh.loops) != q.size or not len(q):
        raise ValueError("Check evaluated quad count")
    mesh.polygons.foreach_get("vertices", q.ravel())
    parent = np.empty(len(q), np.int32)
    mesh.attributes[SOURCE].data.foreach_get("value", parent)
    ix, inv, use, n = x.mapping["Master"]
    idx = inv[q]
    keep = (idx >= 0).all(axis=1) & np.isin(
        parent - 1, np.unique(x.parent[x.part == 0])
    )
    if keep.sum() != np.count_nonzero(x.part == 0) // 2 or not np.array_equal(
        parent[keep] - 1, x.parent[x.part == 0][::2]
    ):
        raise ValueError("Changed material indexing")
    return idx[keep], parent[keep] - 1


def run(master, label, modifier, levels, frames, gate=False):
    start = monotonic()
    x = Evaluator(master)
    take = list(sequence(x.recipe["actions"]))
    ids = list(range(len(take))) if not frames else sorted(set(frames))
    mod = x.body.modifiers.get(modifier)
    if (
        mod is None
        or not mod.show_viewport
        or not ids
        or min(ids) < 0
        or max(ids) >= len(take)
        or not levels
        or len(set(levels)) != len(levels)
    ):
        raise ValueError("Check active layer and frame selection")
    path = CACHE / valid(label)
    path.mkdir()
    report = dict(
        master=master,
        sha=x.sha,
        modifier=modifier,
        fps=FPS,
        recipe=digest(HOME / master / "recipes.json"),
        readings=[],
    )
    bad = 0
    for level in levels:
        aim(x.rig, {})
        x.select(level)
        x.close()
        q, parent = faces(x)
        for i in ids:
            name, _, state = take[i]
            aim(x.rig, state)
            p = x.frame(state)[0]
            mod.show_viewport = False
            try:
                v = x.frame(state)[0]
            finally:
                mod.show_viewport = True
            stats = measure(v, p, q, parent)
            report["readings"].append(dict(level=level, frame=i, action=name, **stats))
            bad += int(stats["status"] == "failed")
            report["seconds"] = round(monotonic() - start, 2)
            print(
                level,
                i,
                name,
                stats["status"],
                *[round(stats.get(j, 1), 5) for j in ("short", "long", "cosine")],
                stats.get("worst_short", {}).get("parent"),
                report["seconds"],
                flush=True
            )
            write(path / "layers.json", report)
    if gate and (bad or not any(r["active"] for r in report["readings"])):
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--modifier", default="Conjunctival slide")
    cli.add_argument("--levels", type=int, nargs="+", default=[4])
    cli.add_argument("--frames", type=int, nargs="+")
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
