"""Fit upper and lower lip support to the original editable keys as a bank."""

from time import monotonic
import argparse
import numpy as np
from target import read, write, HOME, digest
from cache100 import valid
from harness.lip_support import Support
from conform import islands
from lip_rings import BOOTH
from buccal100 import study, rigid
from occlusion100 import conflicts
from perform import actions


def frame(wall):
    root = HOME / valid(wall)
    trial = read(root / "trial.json")
    cfg = trial["cfg"]
    d, fit, base, lining = study(cfg["source"], cfg["arch"])
    if str(d["sha"]) != trial["sha"] or trial["wall"] != digest(root / "wall.npy"):
        raise ValueError("Check pose bank")
    x = np.load(root / "wall.npy")
    v = rigid(d, fit)
    face = d["ix"] < len(base)
    ids = d["ix"][face]
    v[:, face] += x[ids]
    q, _, _ = islands()
    mask = np.isin(
        np.arange(len(base)), np.r_[lining.inner, np.unique(np.asarray(BOOTH)[:, :5])]
    )
    support = Support(q, d["lip"], mask)
    tri = d["t"][np.isin(d["r"], [4, 6])]
    return d, v, face, ids, support, tri, base + x, trial


def states(d):
    rec = read(HOME / str(d["source"]) / "recipes.json")
    presets = actions()
    presets["seal"] = {"mouthClose": 1.0, "jawOpen": 1.0}
    presets.update({"pose_" + k: row["controls"] for k, row in rec["actions"].items()})
    return {
        str(k): presets.get(k, {str(k): 1.0})
        for k in d["names"]
        if not k.startswith("Detail ")
    }


def mapping(poses, keys):
    return np.array([[float(w.get(k, 0)) for k in keys] for w in poses.values()])


def solve(label, wall, margin=0.43, radius=5.0, spacing=0.65, cycles=3):
    start = monotonic()
    cfg = dict(
        label=label,
        wall=wall,
        margin=margin,
        radius=radius,
        spacing=spacing,
        cycles=cycles,
    )
    d, v, face, ids, support, tri, rest, trial = frame(wall)
    out = HOME / valid(label)
    weights = states(d)
    selected = list(weights)
    indices = [list(d["names"]).index(k) for k in selected]
    pose = v[indices]
    keys = sorted(
        {
            name
            for row in weights.values()
            for name in row
            if name.startswith(("mouth", "jaw", "Detail "))
        }
    )
    R = mapping(weights, keys)
    delta = np.zeros((len(keys), len(rest)))
    history = []
    # Fit directly to the control bank first. A posed detail target is
    # allowed to undo a component correction when there's already clearance.
    merged = pose.copy()
    for n in range(cycles):
        before = merged.copy()
        log = {}
        for i, k in enumerate(selected):
            row = R[i]
            key = "Detail " + k.removeprefix("pose_").title()
            detailed = key in keys and key in weights[k]
            if n == 0 and not (k in keys or detailed):
                continue
            if n and detailed:
                continue
            if n == 0 and detailed:
                before[i] = pose[i]
            p = rest.copy()
            p[ids] = before[i, face]
            dy, info = support.correct(
                p, tri, before[i], margin=margin, radius=radius, spacing=spacing
            )
            if info["samples"]:
                log[k] = info
            if detailed:
                j = keys.index(key)
                delta[j] += (dy[:, 2] - row @ delta) / row[j]
            elif k in keys:
                delta[keys.index(k)] += dy[:, 2]
            elif info["samples"] and row @ row > 1.0e-6:
                delta += np.outer(row / (row @ row), dy[:, 2])
        merged = pose.copy()
        merged[:, face, 2] += R @ delta[:, ids]
        tmp = v.copy()
        tmp[indices] = merged
        bad = conflicts(d, tmp, selected)
        print(
            n,
            len(log),
            len(bad),
            list(bad.items())[:4],
            round(monotonic() - start, 2),
            flush=True,
        )
        history.append(dict(active=log, bad=bad))
        if not bad:
            break
    out.mkdir(exist_ok=True, parents=True)
    pack = {}
    for k, z in zip(keys, delta):
        if abs(z).max() > 1.0e-7:
            pack[k] = np.zeros_like(rest)
            pack[k][:, 2] = z
    np.savez_compressed(out / "changes.npz", **pack)
    write(
        out / "changes.json",
        dict(
            wall=trial["wall"],
            cfg=cfg,
            history=history,
            keys=list(pack),
            file=digest(out / "changes.npz"),
            seconds=round(monotonic() - start, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--wall", required=True)
    cli.add_argument("--margin", type=float, default=0.43)
    cli.add_argument("--radius", type=float, default=5.0)
    cli.add_argument("--spacing", type=float, default=0.65)
    cli.add_argument("--cycles", type=int, default=3)
    solve(**vars(cli.parse_args()))
