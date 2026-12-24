"""Keep the gaze controls independent while the crease crosses the globe."""

import argparse
import shutil
import time
import numpy as np
from scipy import sparse
from target import HOME, write, digest
from harness.motion_guard import restore, Site
from harness.elastic import limit_operator
from harness.patch import subset
from base import triangles
from multires import refinement
from harness.optics import shell


def sites(layers, ball, nlevels=2):
    centre, r = ball
    ground = layers[0]["v"]
    q = layers[0]["q"]
    ids, sub = subset(
        q, np.all(abs(ground - centre) < np.array([0.021, 0.017, 0.024]), axis=1), 3
    )
    current = ids.copy()
    P = sparse.eye(len(ids), format="csr")
    globe, tags, _ = shell(r)
    result = []
    for i, layer in enumerate(layers[: nlevels + 1]):
        if i:
            current, sub, op = refinement(q, layer["q"], current, sub)
            q = layer["q"]
            P = op @ P
            L = limit_operator(sub, len(current))
        else:
            L = sparse.eye(len(ids), format="csr")
        points = (layer["v"][current] - centre) * 1000
        a = L @ P
        combined = sparse.vstack(
            (a, sparse.csr_matrix((len(globe), len(ids)))), format="csr"
        )
        result.append(
            Site(
                np.vstack((L @ points, globe * 1000)),
                combined,
                np.vstack((triangles(sub), tags + len(points))),
            )
        )
    return ids, result


def run(source, label, margin=0.034, levels=2):
    start = time.monotonic()
    src = HOME / source
    dst = HOME / label
    if dst == src:
        raise ValueError("Keep the control")
    layers = [dict(np.load(src / f"level{i}.npz")) for i in range(levels + 1)]
    eyes = dict(np.load(src / "blink.npz"))
    fields = dict(np.load(src / "face.npz"))
    result = {}
    for side in ("Left", "Right"):
        ids, charts = sites(layers, eyes[side], levels)
        for k in ("Down", "Up", "In", "Out"):
            key = "eyeLook" + k + side
            orig = fields[key][ids] * 1000.0
            fit, stats = restore(charts, orig, margin=margin)
            result[key] = stats
            if stats["peak_mm"]:
                fields[key][ids] = fit * 0.001
            print(key, stats, flush=True)
    dst.mkdir(exist_ok=True, parents=True)
    for f in [
        *src.glob("level*.npz"),
        src / "blink.npz",
        src / "oral.npz",
        src / "joints.npz",
    ]:
        shutil.copyfile(f, dst / f.name)
    np.savez_compressed(dst / "face.npz", **fields)
    write(
        dst / "gaze.json",
        dict(
            source=source,
            input=digest(src / "face.npz"),
            levels=levels,
            margin=margin,
            records=result,
            seconds=round(time.monotonic() - start, 3),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="planes")
    cli.add_argument("--label", required=True)
    cli.add_argument("--margin", type=float, default=0.034)
    cli.add_argument("--levels", type=int, choices=[1, 2, 3], default=2)
    run(**vars(cli.parse_args()))
