"""Audit changes in normal jumps at cage lines and inside quads, in motion."""

import argparse
import time
import numpy as np
from inspect_master import open_file, bpy, evaluated
from multires import add_grid, LABEL
from quality import strains
from studio import save, render, board
from target import SUBJECT, HOME, write
from base import unit


def identify(body):
    add_grid(body.data)
    base = evaluated(1, False)
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = body.evaluated_get(graph).data
    q = np.empty((len(mesh.polygons), 4), "i")
    mesh.loops.foreach_get("vertex_index", q.ravel())
    uv = np.empty((len(mesh.loops), 2), "f")
    mesh.uv_layers[LABEL].data.foreach_get("uv", uv.ravel())
    on_line = np.zeros(len(base), bool)
    on_line[q.ravel()] = np.any(np.abs(uv - np.round(uv)) < 1e-4, axis=1)
    return base, q, on_line


def angles(v, q, edges):
    nr = unit(np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]]))
    near = nr[edges]
    return np.degrees(
        2
        * np.arcsin(
            np.clip(np.linalg.norm(near[:, 0] - near[:, 1], axis=1) * 0.5, 0, 1)
        )
    )


def scan(v, q, on, centre, radius):
    # Compare interior edges to the exact original cage boundaries, at one subdivision.
    z = np.linalg.norm(v - centre, axis=1) < radius
    q = q[z[q].all(1)]
    idx, lq = np.unique(q.ravel(), return_inverse=True)
    lq = lq.reshape(-1, 4)
    line = on[idx]
    t = np.vstack([lq[:, [0, 1, 2]], lq[:, [0, 2, 3]]])
    a, b = lq.ravel(), np.roll(lq, -1, 1).ravel()
    key = np.minimum(a, b) * np.int64(len(idx)) + np.maximum(a, b)
    order = np.argsort(key)
    keep = np.flatnonzero(np.diff(key[order]) == 0)
    pairs = order[np.array([keep, keep + 1]).T]
    at = line[a[pairs[:, 0]]] & line[b[pairs[:, 0]]]
    ref = v[idx]
    init = angles(ref, lq, pairs // 4)

    def test(after):
        p = after[idx]
        delta = abs(angles(p, lq, pairs // 4) - init)
        lo, hi = strains(ref, p, t)

        def quant(x):
            return np.round(np.percentile(x, [50, 90, 99, 100]), 5).tolist()

        return dict(
            cage=quant(delta[at]),
            inside=quant(delta[~at]),
            stretch=quant(hi),
            min_stretch=float(lo.min()),
        )

    return test


def compare(labels, name, source, level, frame):
    src = HOME / source
    shift = np.array([0.0, -np.load(src / "level0.npz")["v"][:, 1].min(), 0.0])
    centres = {
        k: (p[0] + shift) * 1.0e3 for k, p in np.load(src / "joints.npz").items()
    }
    report = {}
    rows = []
    for label in labels:
        t = time.monotonic()
        body, rig = open_file(HOME / label)
        body.modifiers["Sculpt detail"].levels = level
        v, q, on = identify(body)
        start = time.monotonic()
        after = evaluated(frame, False)
        sample = time.monotonic() - start
        row = []
        part = {}
        for k, r, yaw, up, light in [
            ("LeftLeg", 108, 156, 56, -23),
            ("LeftLeg", 108, -42, 31, 42),
            ("LeftForeArm", 84, 162, 28, -52),
            ("LeftArm", 118, -37, 29, 53),
        ]:
            centre = centres[k]
            d = np.linalg.norm(v - centre, axis=1)
            if k not in part:
                part[k] = scan(v, q, on, centre, r)(after)
            crop = d < r * 0.8
            x = v[crop] - centre
            y = after[crop]
            a, _, b = np.linalg.svd((y - y.mean(0)).T @ (x - x.mean(0)))
            R = a @ b
            focus = y.mean(0) - R @ x.mean(0)
            limit = r * 2.7
            cut = q[(d[q] < limit).all(1)]
            ids, lq = np.unique(cut.ravel(), return_inverse=True)
            lq = lq.reshape(-1, 4)
            tri = np.vstack([lq[:, [0, 1, 2]], lq[:, [0, 2, 3]]])
            row.append(
                render(
                    (after[ids] - focus) @ R,
                    tri,
                    (0, 0, 0),
                    yaw=yaw,
                    light=light,
                    up=up,
                    span=r * 1.72,
                    size=(538, 568),
                )
            )
        rows.append(row)
        report[label] = dict(evaluate=sample, parts=part, seconds=time.monotonic() - t)
        print(
            label,
            "seconds",
            round(sample, 3),
            {
                k: (
                    round(a["cage"][2], 3),
                    round(a["inside"][2], 3),
                    round(a["stretch"][3], 2),
                )
                for k, a in part.items()
            },
            flush=True,
        )
    dest = HOME / "review"
    save(
        board(
            rows,
            ["Posterior knee", "Anterior knee", "Elbow", "Shoulder"],
            title=f"{SUBJECT.title}        •        L{level}    ·    frame {frame}    ·    "
            + "    /    ".join(labels),
        ),
        dest / (name + ".jpg"),
    )
    write(dest / (name + ".json"), dict(level=level, frame=frame, report=report))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("labels", nargs="+")
    cli.add_argument("--level", type=int, default=3)
    cli.add_argument("--source", default="levelled")
    cli.add_argument("--frame", type=int, default=97)
    cli.add_argument("--name", required=True)
    compare(**vars(cli.parse_args()))
