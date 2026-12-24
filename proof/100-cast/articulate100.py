"""Preserve an inserted local patch during corresponding facial actions.

The patch indices define a subdivision chart. Only offending controls change.
Run after installing the patch and before building the master.
"""

import argparse
import time
import shutil
import numpy as np
from scipy import sparse
from target import HOME, write, read, digest
from harness.motion_guard import restore, Site
from harness.elastic import limit_operator
from base import triangles
from multires import refinement


def motion_charts(src, patch, levels):
    ids, sub = patch["idx"], patch["q"]
    data = np.load(src / "level0.npz")
    q = data["q"]
    if not np.array_equal(q[np.isin(q, ids).all(1)], ids[sub]):
        raise ValueError("Check patch topology")
    op = sparse.eye(len(ids), format="csr")
    sites = [Site(data["v"][ids] * 1000, op, triangles(sub))]
    for i in range(1, levels + 1):
        layer = np.load(src / f"level{i}.npz")
        next_q = layer["q"]
        ids, sub, M = refinement(q, next_q, ids, sub)
        op = M @ op
        L = limit_operator(sub, len(ids))
        # Skip the artificial patch border where the open chart and full
        # limit have different one-ring support.
        use = (
            np.bincount(sub.ravel(), minlength=len(ids))
            == np.bincount(next_q.ravel(), minlength=len(layer["v"]))[ids]
        )
        tri = triangles(sub[use[sub].all(1)])
        sites.append(Site(L @ (layer["v"][ids] * 1000), L @ op, tri))
        q = next_q
    return sites


def run(source, patch, key, label, levels=3, margin=0.046, keys=None, master=None):
    start = time.monotonic()
    out, src, region = [HOME / k for k in (label, source, patch)]
    if src == out or out == region or any(p.parent != HOME for p in (src, out, region)):
        raise ValueError("Choose local, distinct outputs")
    path = region / (key + ".npz")
    if path.parent != region or read(region / "trial.json")["variants"][key][
        "sha256"
    ] != digest(path):
        raise ValueError("Check source patch")
    shape = np.load(path)
    if master:
        from reloaded100 import Readback

        probe = Readback(src, master, shape, levels)
    else:
        sites = motion_charts(src, shape, levels)
    ids = shape["idx"]
    fields = dict(np.load(src / "face.npz"))
    results = {}
    for name in keys or sorted(fields):
        controls = [name, "jawOpen"] if name == "mouthClose" else [name]
        original = fields[name][ids] * 1000
        motion = sum(fields[k][ids] * 1000 for k in controls)
        if np.max(np.linalg.norm(motion, axis=1)) < 0.02:
            continue
        if master:
            sites = probe.sites(controls, motion)
        corrected, meta = restore(sites, motion, margin=margin)
        results[name] = meta
        if meta["peak_mm"] > 0:
            fields[name][ids] = (original + corrected - motion) * 0.001
            print(name, meta, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    for f in [
        *src.glob("level*.npz"),
        src / "blink.npz",
        src / "oral.npz",
        src / "joints.npz",
    ]:
        shutil.copyfile(f, out / f.name)
    np.savez_compressed(out / "face.npz", **fields)
    elapsed = round(time.monotonic() - start, 3)
    write(
        out / "motion.json",
        dict(
            source=source,
            master=master,
            controls=digest(src / "face.npz"),
            surface=digest(src / "level0.npz"),
            patch=digest(path),
            records=results,
            seconds=elapsed,
            margin=margin,
            levels=levels,
        ),
    )
    print("sampled", len(results), "seconds", elapsed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="balanced")
    cli.add_argument("--patch", default="ventricle")
    cli.add_argument("--key", default="estimate")
    cli.add_argument("--label", required=True)
    cli.add_argument("--margin", type=float, default=0.046)
    cli.add_argument("--levels", type=int, default=3, choices=[1, 2, 3, 4])
    cli.add_argument("--master")
    cli.add_argument("--keys", nargs="+")
    run(**vars(cli.parse_args()))
