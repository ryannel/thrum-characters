"""Cache sampled jaw poses and the known-clear mouth cage for paired diagnostics."""

from time import monotonic
import argparse
import numpy as np
from data107 import valid, write, read, source, digest, OUT
from registered import performance
from harness.dental_surface import Arch
from articulation100 import arrangements
from passage import sequence
from target import HOME
from perform import setup, change
from oral_stack import skin_operator
from conform import islands
import bpy
from scipy import sparse


def excursions(n):
    from articulation100 import blend

    if not 16 <= n <= 400:
        raise ValueError("Check jaw step count")
    for k in ("jawOpen", "jawForward", "jawLeft", "jawRight", "tongueOut"):
        end = {k: 1.0}
        if k == "tongueOut":
            end["jawOpen"] = 0.68
        for j in range(1, n):
            u = j / n
            yield f"path/{k}/{j}_{n}", blend({}, end, u)


def run(tag, host="slip3", source_name="fields1", level=0, steps=0):
    out = OUT / valid(tag)
    out.mkdir()
    t0 = monotonic()
    f = source(source_name)
    folder = HOME / valid(host)
    h = f.poses[host]
    _, q = next(performance(host, ["smile"], level))
    arc = Arch.from_open(q)
    if q.sha != f.meta["poses"][host]["master"]:
        raise ValueError("Check evaluated rig")
    v = q.neutral
    marks = h["neutral"][np.unique(h["tri"][np.isin(h["part"], [5, 6, 8])])]
    if not np.allclose(marks, arc.rest, atol=0.00005, rtol=0):
        raise ValueError("Dental mesh changed")
    recipe = read(folder / "recipes.json")
    keys, _, base, _, _ = setup(folder, level)
    ix = q.source_indices
    shift = q.neutral - base[ix]
    if np.max(np.ptp(shift, axis=0)) > 0.003:
        raise ValueError("Check reference")
    # Keep complete tongue and dentition, with a large skin margin.
    center = arc.rest.mean(0)
    mask = np.all(abs(v - center) < np.array([66.0, 62.0, 74.0]), axis=1)
    sel = ((q.part == 1) & mask[q.tri].any(1)) | (q.part >= 5)
    pts, t = np.unique(q.tri[sel], return_inverse=True)
    t = t.reshape(-1, 3)
    teeth = np.flatnonzero(np.isin(pts, arc.idx))
    if not np.array_equal(pts[teeth], arc.idx):
        raise ValueError("Dental indexing")
    states = [("rest", {})] + [
        ("target/" + k, r["controls"]) for k, r in recipe["actions"].items()
    ]
    states += list(arrangements([k.name for k in keys], recipe, extra=True))
    states += [
        (f"take/{j:03}" + "/" + name, c)
        for j, (name, _, c) in enumerate(sequence(recipe["actions"]))
    ]
    if steps:
        states.extend(excursions(steps))
    if len(set(name for name, _ in states)) != len(states):
        raise ValueError("Check state order")
    skin = np.unique(t[q.part[sel] == 1])
    tongue = np.unique(t[q.part[sel] == 7])
    if not np.array_equal(np.r_[skin, tongue, teeth], np.arange(len(pts))):
        raise ValueError("Check material order")
    support = skin_operator(bpy.data.objects["Master"], islands()[0], level)[
        ix[pts[skin]]
    ]
    sparse.save_npz(out / "operator.npz", support)
    all_rot = []
    all_d = []
    drive = []
    all_centers = []
    stats = {}
    for i, (name, controls) in enumerate(states):
        x = change(keys, controls)[ix] + shift
        rot = arc.placement(x)
        drive.append(float(keys["Corrective jaw glide"].value))
        all_rot.append(rot)
        all_centers.append(x[arc.idx[arc.moving]].mean(0))
        all_d.append((x[pts] - v[pts]).astype("f"))
        stats[name] = dict(index=i, controls=controls)
        if i % 50 == 0:
            print("sample", i, len(pts), round(monotonic() - t0, 2), flush=True)
    np.savez_compressed(
        out / "travel.npz",
        R=all_rot,
        c=all_centers,
        d=all_d,
        rest=v[pts],
        ix=ix[pts],
        teeth=teeth,
        tri=t,
        part=q.part[sel],
        moving=arc.moving,
        anchor=center,
        skin=skin,
        tongue=tongue,
        glide=drive,
    )
    seconds = round(monotonic() - t0, 2)
    write(
        out / "travel.json",
        dict(
            source=source_name,
            inputs=f.meta["seal"],
            host=host,
            master=q.sha,
            level=level,
            steps=steps,
            operator=digest(out / "operator.npz"),
            names=[k for k, _ in states],
            states=stats,
            file=digest(out / "travel.npz"),
            seconds=seconds,
        ),
    )
    print(tag, len(states), len(pts), len(teeth), seconds, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--level", type=int, default=0)
    cli.add_argument("--steps", default=0, type=int)
    run(**vars(cli.parse_args()))
