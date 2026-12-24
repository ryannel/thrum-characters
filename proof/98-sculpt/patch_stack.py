"""Insert an edit into a subdivision pyramid with an explicit low-frequency cage.

A patch is an additive change on one level, with stable global vertex indices.
Coarser levels inherit a regularized approximation. The original finer
differentials remain intact. The patch can be removed by replaying without it.
"""

import argparse
import time
import shutil
import numpy as np
from scipy import sparse
from target import HOME, digest, read, write
from harness.surface import linear, adjacency
from harness.contact import crossings
from harness.pads import perimeter
from base import triangles, catmull
from multires import limit
from multires import refinement
from foot_layers import relative_area


def restrict(q, op, motion, ridge=0.005, tension=0.05):
    n = op.shape[1]
    hard = np.linalg.norm(motion, axis=1) > 1.0e-12
    active = (op.T @ hard.astype(float)) > 1.0e-4
    if not active.any():
        return np.zeros((n, 3))
    d = adjacency(q, n)[2][:, active]
    A = op[:, active]
    M = A.T @ A + ridge * sparse.eye(A.shape[1]) + tension * (d.T @ d)
    x = np.zeros((n, 3))
    x[active] = linear(M, A.T @ motion)
    return x


def lift(src, level, patch, lower=True):
    idx = patch["idx"]
    result = {}
    layer = np.load(src / f"level{level}.npz")
    q = layer["q"]
    count = len(layer["v"])
    if (
        idx.min() < 0
        or idx.max() >= count
        or idx.size != np.unique(idx).size
        or patch["delta"].shape != (len(idx), 3)
    ):
        raise ValueError("Check patch indices or displacement")
    if np.max(abs(patch["delta"][perimeter(patch["q"])]), initial=0) > 1.0e-12:
        raise ValueError("Patch reaches an open edge")
    motion = np.zeros((count, 3))
    motion[idx] = patch["delta"]
    if not np.isfinite(motion).all():
        raise ValueError("Nonfinite patch")
    for j in range(level, 0, -1):
        parent = np.load(src / f"level{j - 1}.npz")
        control = parent["q"]
        op, quad = catmull(len(parent["v"]), control)
        if not np.array_equal(quad, q):
            raise ValueError("Incompatible hierarchy")
        coarse = restrict(control, op, motion) if lower else np.zeros((op.shape[1], 3))
        result[j] = (motion, motion - op @ coarse)
        motion = coarse
        q = control
    result[0] = (motion, motion)
    return result


def audit(x, y, q):
    u = limit(x, q)
    z = limit(y, q)
    f = triangles(q)
    r = min(relative_area(x, y, q), relative_area(u, z, q))
    hits = [len(crossings(mesh, f)) for mesh in (y, z)]
    if r < 0.3 or any(hits):
        raise ValueError(("Deformation failed", r, hits))
    return dict(
        pairs=hits,
        minimum_area=float(r),
        mm=float(np.linalg.norm(x - y, axis=1).max() * 1000),
    )


def apply(src, out, patch, level, levels=4, lower=True):
    if out == src or not 0 <= level <= levels <= 4:
        raise ValueError("Check hierarchy parameters")
    out.mkdir(exist_ok=True, parents=True)
    stats = dict(
        incoming={},
        output={},
        source=src.name,
        from_level=level,
        coarse=lower,
        levels={},
    )
    layers = lift(src, level, patch, lower)
    idx = patch["idx"]
    sub = patch["q"]
    motion = patch["delta"]
    for file in ("face.npz", "joints.npz", "blink.npz", "oral.npz"):
        stats["incoming"][file] = digest(src / file)
        shutil.copyfile(src / file, out / file)
        stats["output"][file] = digest(out / file)
    parent = None
    for i in range(levels + 1):
        file = f"level{i}.npz"
        layer = dict(np.load(src / file))
        stats["incoming"][file] = digest(src / file)
        v, q = layer["v"], layer["q"]
        if i <= level:
            move, detail = layers[i]
            stats["levels"][str(i)] = audit(v, v + move, q)
            v += move
            layer["delta"] += detail
        else:
            idx, sub, op = refinement(parent, q, idx, sub)
            motion = op @ motion
            if np.max(np.abs(motion[perimeter(sub)]), initial=0) > 1.0e-12:
                raise ValueError("Unexpected change at open patch edge")
            stats["levels"][str(i)] = audit(v[idx], v[idx] + motion, sub)
            v[idx] += motion
        print(i, stats["levels"][str(i)], flush=True)
        np.savez(out / file, **layer)
        stats["output"][file] = digest(out / file)
        parent = q
    return stats


def run(label, patch="clean6", key="r10.5", levels=4, freeze=False, index="fair"):
    t = time.monotonic()
    p = HOME / patch
    meta = read(p / (index + ".json"))
    src = HOME / meta["source"]
    level = meta["level"]
    file = p / (key + ".npz")
    if (
        meta["fingerprint"] != read(HOME / "lock.json")["fingerprint"]
        or meta["parent"] != digest(src / f"level{level}.npz")
        or meta["variants"][key]["sha256"] != digest(file)
    ):
        raise ValueError("Stale edit")
    out = HOME / label
    if out in [src, p] or any((out / f"level{i}.npz").exists() for i in range(5)):
        raise FileExistsError("Use an unused output label")
    stats = apply(src, out, dict(np.load(file)), level, levels, not freeze)
    stats.update(
        index=index,
        patch=patch,
        key=key,
        sha256=digest(file),
        seconds=time.monotonic() - t,
    )
    write(out / "weave.json", stats)
    print("seconds", stats["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--patch", default="clean6")
    cli.add_argument("--key", default="r10.5")
    cli.add_argument("--index", default="fair")
    cli.add_argument("--levels", default=4, type=int)
    cli.add_argument("--freeze", action="store_true")
    run(**vars(cli.parse_args()))
