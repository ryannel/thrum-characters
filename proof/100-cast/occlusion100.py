"""Evaluate labial and tongue clearance against the moving rigid arches."""

from time import monotonic
import argparse
import numpy as np
from cache100 import valid
from target import HOME, SUBJECT, read, digest
from perform import setup, change
from interior import components
from bite100 import expand
from master import AXES
import bpy


def cache(master, label, level):
    start = monotonic()
    src = HOME / valid(master)
    out = HOME / valid(label)
    if src == out:
        raise ValueError("Choose a separate output")
    out.mkdir(exist_ok=True, parents=True)
    rec = read(src / "recipes.json")
    data = np.load(HOME / rec["options"]["src"] / "basis.npz")
    shift = np.array([0, float(data["ground"]), 0])
    keys, rig, v, t, r = setup(src, level)
    lips = data["limit"][[474, 493]].mean(0)
    rel = v + shift - lips
    skin = np.all(np.abs(rel[:, :2]) < [60, 71], axis=1) & (rel[:, 2] > -113)
    use = (r >= 4) | ((r == 0) & skin[t].any(1))
    t = t[use]
    r = r[use]
    ix, tri = np.unique(t, return_inverse=True)
    tri = tri.reshape(-1, 3)
    teeth = np.unique(t[np.isin(r, [4, 6])])
    tongue = np.unique(t[r == 5])
    o = bpy.data.objects["Teeth"]
    if len(teeth) != len(o.data.vertices):
        raise ValueError("Check evaluated dental topology")
    jaw = o.vertex_groups["Jaw"].index
    low = np.array(
        [
            any(g.group == jaw and g.weight > 0.5 for g in vert.groups)
            for vert in o.data.vertices
        ]
    )
    poses = expand(keys)
    for name, row in rec["actions"].items():
        poses["pose_" + name] = row["controls"]
    ps = []
    turns = []
    for name, ctrl in poses.items():
        p = change(keys, ctrl)
        ps.append((p[ix] + shift).astype("f"))
        mat = (
            rig.pose.bones["Jaw"].matrix @ rig.data.bones["Jaw"].matrix_local.inverted()
        )
        turns.append(AXES.T @ np.array(mat.to_3x3()).T @ AXES)
    file = out / f"assay{level}.npz"
    np.savez_compressed(
        file,
        t=tri,
        r=r,
        p=np.array(ps),
        names=list(poses),
        turns=np.array(turns),
        high=np.searchsorted(ix, teeth[~low]),
        low=np.searchsorted(ix, teeth[low]),
        soft=np.searchsorted(ix, tongue),
        lip=lips,
        ix=ix,
        source=master,
        sha=digest(src / SUBJECT.blend),
        ground=shift[1],
    )
    print(
        master,
        level,
        len(ix),
        len(tri),
        len(poses),
        round(monotonic() - start, 2),
        flush=True,
    )


def cached(label, level):
    with np.load(HOME / valid(label) / f"assay{level}.npz") as f:
        d = dict(f)
    if digest(HOME / str(d["source"]) / SUBJECT.blend) != str(d["sha"]):
        raise ValueError("Check source")
    return d


def retarget(d, shift):
    if shift.shape != d["p"][0].shape:
        raise ValueError("Unexpected vertices")
    pos = d["p"].astype(float)
    pos[:, d["high"]] += shift[d["high"]]
    pos[:, d["low"]] += shift[d["low"]] @ d["turns"]
    pos[:, d["soft"]] += shift[d["soft"]]
    return pos


def conflicts(d, pos, selected=None, verbose=False):
    fail = {}
    for name, u in zip(d["names"], pos):
        if selected and name not in selected:
            continue
        counts, pairs = components(u, d["t"], d["r"])
        if counts:
            fail[str(name)] = counts
            if verbose:
                from interior import codes

                r = d["r"]
                tags = codes(r)
                same = tags[pairs[:, 0]] == tags[pairs[:, 1]]
                pairs = pairs[~(same & (r[pairs[:, 0]] != r[pairs[:, 1]]))]
                ids = d["t"][pairs]
                x = u[ids].mean((1, 2))
                print(
                    name,
                    counts,
                    np.unique(np.sort(r[pairs], axis=1), axis=0).tolist(),
                    x.min(0).round(1),
                    x.max(0).round(1),
                )
    return fail


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--master")
    cli.add_argument("--level", type=int, default=0)
    args = cli.parse_args()
    if args.master:
        cache(args.master, args.label, args.level)
    d = cached(args.label, args.level)
    print("baseline", conflicts(d, d["p"]))
