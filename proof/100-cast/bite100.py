"""Calibrate visible tooth exposure independently of mouth width."""

from target import HOME, read, digest, SUBJECT
from cache100 import valid
import numpy as np
from scipy.spatial.transform import Rotation
from interior import components
from time import monotonic


def local(label):
    src = HOME / valid(label)
    args = read(src / "master.json")
    return src, args


def expand(keys):
    from perform import actions

    poses = actions()
    for k in keys:
        if k.name in ("Basis", "mouthClose", "tongueOut") or k.name.startswith(
            ("Corrective ", "Chest ", "brow", "eye")
        ):
            continue
        poses[k.name] = {k.name: 1}
    poses["seal"] = {"mouthClose": 1.0, "jawOpen": 1.0}
    return poses


def measure(master, src, level):
    from perform import setup, change
    import bpy

    base, _ = local(master)
    folder = HOME / valid(src)
    keys, rig, v, t, r = setup(base, level)
    use = (r >= 4) | (
        (r == 0)
        & (np.abs(v[t, 0]).min(1) < 50)
        & (v[t, 1].max(1) > 1460)
        & (v[t, 1].min(1) < 1575)
        & (v[t, 2].max(1) > 53)
    )
    r = r[use]
    t = t[use]
    ix, tri = np.unique(t, return_inverse=True)
    tri = tri.reshape(-1, 3)
    teeth = np.unique(t[np.isin(r, [4, 6])])
    tongue = np.unique(t[r == 5])
    o = bpy.data.objects["Teeth"]
    if len(teeth) != len(o.data.vertices):
        raise ValueError("Check evaluated dentition")
    low = np.array(
        [v0.groups[0].group == o.vertex_groups["Jaw"].index for v0 in o.data.vertices]
    )
    high = np.searchsorted(ix, teeth[~low])
    low = np.searchsorted(ix, teeth[low])
    soft = np.searchsorted(ix, tongue)
    poses = expand(keys)
    actions = []
    positions = []
    turns = []
    for name, w in poses.items():
        x = change(keys, w)
        actions.append(name)
        positions.append(x[ix])
        from master import AXES

        mat = (
            rig.pose.bones["Jaw"].matrix @ rig.data.bones["Jaw"].matrix_local.inverted()
        )
        turns.append(AXES.T @ np.array(mat.to_3x3()).T @ AXES)
    file = folder / f"dental{level}.npz"
    np.savez_compressed(
        file,
        t=tri,
        r=r,
        base=v[ix],
        p=np.array(positions, dtype="f"),
        high=high,
        low=low,
        soft=soft,
        turns=np.array(turns),
        names=actions,
        source=digest(base / SUBJECT.blend),
    )


def dental_change(x, drop=0.0, forward=0.0, tip=0.0, center=None):
    if center is None:
        center = np.array([0.0, 1529.0, 134.0])
    R = Rotation.from_rotvec([np.deg2rad(tip), 0.0, 0.0]).as_matrix()
    return (x - center) @ (R - np.eye(3)).T + [0.0, -drop, forward]


def scan(src, level, values, selected=None):
    with np.load(HOME / valid(src) / f"dental{level}.npz") as f:
        d = dict(f)
    hi, lo, soft = [d[k] for k in ("high", "low", "soft")]
    for item in values:
        drop, forward, tip, lower, tongue = item
        y = d["base"]
        a = dental_change(y[hi], drop, forward, tip)
        b = dental_change(y[lo], drop * lower, forward, tip * lower)
        bad = {}
        for name, x, R in zip(d["names"], d["p"], d["turns"]):
            if selected and name not in selected:
                continue
            u = x.copy()
            u[hi] += a
            u[lo] += b @ R
            u[soft, 1] -= drop * tongue
            counts, _ = components(u, d["t"], d["r"])
            if counts:
                bad[str(name)] = counts
        yield item, bad


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", default="ease")
    parser.add_argument("--src", default="response")
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--cache", action="store_true")
    args = parser.parse_args()
    start = monotonic()
    if args.cache:
        measure(args.master, args.src, args.level)
    values = [
        (drop, 0.0, 0.0, 1.0, 0.0) for drop in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    ]
    for item, bad in scan(args.src, args.level, values):
        print(item, len(bad), list(bad.items())[:4], flush=True)
    print("Elapsed", round(monotonic() - start, 2))
