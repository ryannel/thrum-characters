"""An editable, reversible higher-resolution tongue over an untouched cage."""

import argparse
from time import monotonic
import numpy as np
from scipy.spatial import cKDTree
from installed import prepare
from surface114 import (
    OUT,
    valid,
    write,
    read,
    digest,
    HOME,
    SUBJECT,
    Source,
    Surface,
    volume,
    closed,
    card,
)
from nodes114 import attach
from resolution import Evaluator, bpy
from inspection.lingual_profile import edge
from inspection.visibility import dice


def weights(tag):
    root = OUT / valid(tag)
    doc = read(root / "result.json")
    file = root / "surface.npz"
    if doc["file"] != digest(file) or doc["screen"] != digest(root / "screen.json"):
        raise ValueError("Check surface fit hashes")
    with np.load(file) as z:
        return doc["seal"], z["quads"], z["weights"]


def run(label, study, master="phoneme1"):
    cfg, src, dst = prepare(master, label, "tongue_surface")
    from inspect_master import open_file

    seal, quads, w = weights(study)
    if seal["file"] != cfg["sha256"]:
        raise ValueError("Unmatched input")
    start = monotonic()
    open_file(src)
    obj = bpy.data.objects["Tongue"]
    if not np.array_equal(quads, [list(f.vertices) for f in obj.data.polygons]):
        raise ValueError("Changed cage")
    n = len(obj.data.shape_keys.key_blocks)
    modifier = attach(obj, w, seal["level"], seal["steps"])
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    dst.mkdir()
    file = dst / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    stats = dict(
        parent=master,
        prior=seal["file"],
        fit=study,
        decision=digest(OUT / study / "result.json"),
        modifier=modifier.name,
        level=seal["level"],
        steps=seal["steps"],
        keys=n,
        seconds=round(monotonic() - start, 2),
    )
    write(dst / "master.json", dict(cfg, sha256=digest(file), tongue_surface=stats))
    write(dst / "recipes.json", dict(read(src / "recipes.json"), master=label))
    print(label, n, stats["seconds"], flush=True)


def inspect(tag, master):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    doc = read(HOME / valid(master) / "master.json")
    layer = doc["tongue_surface"]
    seal, quads, w = weights(layer["fit"])
    x = Source("live6", "shift3")
    e = None
    try:
        S = Surface(x, master=layer["parent"], level=seal["level"], steps=seal["steps"])
        if S.seal != seal:
            raise ValueError("Different surfaces")
        e = Evaluator(master)
        if e.sha != doc["sha256"]:
            raise ValueError("Stale master")
        obj = bpy.data.objects["Tongue"]
        mod = obj.modifiers[layer["modifier"]]
        if (
            len(obj.data.shape_keys.key_blocks) != layer["keys"]
            or not mod.show_render
            or not mod.show_viewport
        ):
            raise ValueError("Missing surface")
        mod.show_viewport = False
        e.select(0)
        base = e.frame(e.states["aa"])[0]
        u = np.unique(e.tri[e.part == 5])
        shift = (x.p[x.z] - base[u]).mean(0)
        raw = float(abs(x.p[x.z] - base[u] - shift).max())
        if raw > 0.001:
            raise ValueError("Unmatched control coordinates")
        mod.show_viewport = True
        e.select(0)
        a = np.flatnonzero(e.part == 5)
        z = np.unique(e.tri[a])
        t = e.tri[a] - z[0]
        if not np.all(np.diff(z) == 1):
            raise ValueError("Unexpected topology")
        closed(t, len(z))
        q = S.L.apply(S.rest, w, S.steps)
        dist, order = cKDTree(q).query(e.neutral[z] + shift - x.o)
        if (
            len(np.unique(order)) != len(q)
            or len(order) != len(q)
            or dist.max() > 0.0015
        ):
            raise ValueError(("Invalid refined surface", dist.max()))
        reference = volume(e.neutral[z], t)
        report = {}
        images = {
            "Cage": (x.m, x.p, x.ref.slot),
            "Subdivision": S.render(S.geometry(w * 0.0, "aa")),
        }
        for action, p in x.ref.positions.items():
            pos, tri = e.frame(e.states[action])
            v = pos[z] + shift - x.o
            error = np.linalg.norm(
                v - S.L.apply(p[x.z] - x.o, w, S.steps)[order], axis=1
            )
            live = tri[a] - z[0]
            r = S.inspect(v, t, action)
            entry = report[action] = dict(
                r,
                residual=float(error.max()),
                volume=volume(v, t) / reference - 1.0,
                live_diagonals=int(np.sum((t != live).any(1))),
            )
            if action == "aa":
                m, j, _ = images["Reopened"] = S.render(v, t)
                entry["views"] = {}
                for k, view in x.views.items():
                    labels = m.project(view, j)[1]
                    mask = labels == 6
                    u = entry["views"][k] = dict(
                        area=int(mask.sum()),
                        dice=float(dice(view.z["tongue_likely"], mask)),
                    )
                    if k == "low":
                        u.update(x.edge.read(edge(mask)))
            entry["live"] = (
                S.inspect(v, live, action) if not np.array_equal(t, live) else r
            )
            print(
                action,
                entry["residual"],
                r["contact"],
                r["desk"],
                r["deny"],
                entry["volume"],
                flush=True,
            )
        card(out, S, images)
        ok = all(
            row["residual"] < 0.0015
            and not any(
                test[key]
                for test in (row, row["live"])
                for key in ("contact", "desk", "deny")
            )
            for row in report.values()
        )
        secs = round(monotonic() - tick, 2)
        write(
            out / "reopen.json",
            dict(
                sha=e.sha,
                study=layer,
                poses=report,
                neutral=reference,
                control=raw,
                correspondence=float(dist.max()),
                fixed_and_live_ok=ok,
                seconds=secs,
            ),
        )
        print(tag, secs, ok, flush=True)
        if not ok:
            raise SystemExit(2)
    finally:
        if e is not None:
            e.close()
        x.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    task = cli.add_subparsers(dest="action", required=True)
    build = task.add_parser("build")
    build.add_argument("label")
    build.add_argument("study")
    build.add_argument("--master", default="phoneme1")
    test = task.add_parser("reopen")
    test.add_argument("tag")
    test.add_argument("master")
    args = vars(cli.parse_args())
    {"build": run, "reopen": inspect}[args.pop("action")](**args)
