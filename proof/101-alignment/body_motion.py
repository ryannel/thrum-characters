"""Audit an entire planted take on the reopened master. Fixed rest regions and topology."""

import argparse
from time import monotonic
import numpy as np
from target import write, digest, SUBJECT, HOME
from inspect_master import evaluated, open_file, bpy
from master import AXES
from body_guides import transforms
from archive101 import CACHE
from cache100 import valid
from inspection.mechanics import Regions, floor_contact
from inspection.volume import bands, Partition
from inspection.kinetics import labels, axes, REQUIRED
from inspection.contacts import Contacts
from inspection.records import signature


def orientation(rig):
    return {
        k: AXES.T
        @ np.asarray(
            (
                rig.pose.bones[k].matrix @ rig.data.bones[k].matrix_local.inverted()
            ).to_3x3()
        )
        @ AXES
        for k in REQUIRED
    }


def faces(t):
    # A deformed quad can flip its diagonal. The four corners and the
    # parent order must still match. No comparison across remeshing.
    ids = np.sort(t.reshape(-1, 6), axis=1)
    keep = np.c_[np.ones(len(ids), bool), np.diff(ids, axis=1) > 0]
    if (keep.sum(1) != 4).any():
        raise ValueError("Check evaluated quad order")
    return ids[keep].reshape(-1, 4)


def sample(f):
    v, t, r = evaluated(f)
    t = t[r == 0]
    return v[: t.max() + 1].astype(float), t


def signals(rig, joints, R):
    return signature({k: np.r_[joints[k], R[k]].round(6).tolist() for k in REQUIRED})


def problems(mask, pairs):
    return {
        str(k): int(n)
        for k, n in zip(*np.unique(mask[pairs.ravel()], return_counts=True))
    }


def run(master, label, level=1, start=1, end=145, video=False, gate=False):
    tic = monotonic()
    path = HOME / valid(master)
    root = CACHE / valid(label)
    body, rig = open_file(path)
    detail = body.modifiers["Sculpt detail"]
    scene = bpy.context.scene
    fps = scene.render.fps / scene.render.fps_base
    if not (0 <= level <= detail.total_levels and 1 <= start < end <= scene.frame_end):
        raise ValueError(f"Check level and timeline ending at {scene.frame_end}")
    detail.levels = level
    root.mkdir(exist_ok=False)
    v, t = sample(1)
    j = transforms(rig)
    c = v[t].mean(axis=1)
    regions = labels(c, j)
    quads = faces(t)
    cut = Partition.from_mesh(v, t, bands(c, j))
    ref = cut.measure(v)
    scale = j["Head"][1, 1] / 1700.0
    tracks = Regions(v, t, regions, j, fps)
    info = dict(
        subject=SUBJECT.stem,
        master=master,
        asset=digest(path / SUBJECT.blend),
        level=level,
        fps=fps,
        start=start,
        end=end,
        scale=float(scale),
        neutral=ref,
        topology=signature(t.tolist()),
        frames=[],
    )
    if video:
        from body_film import Recorder

        movie = Recorder(root, master, fps, v, t, j, regions, cut, ref, end)
    bad = 0
    prev = None
    with Contacts(v, t) as fixed:
        try:
            for f in range(start, end + 1):
                p, t2 = sample(f)
                jp = transforms(rig)
                rot = orientation(rig)
                changed = int(np.sum((t != t2).any(1)))
                if p.shape != v.shape or not np.array_equal(quads, faces(t2)):
                    raise ValueError("Check evaluated point order")
                a = fixed.pairs(p)
                b = a
                if changed:
                    with Contacts(p, t2) as live:
                        b = live.pairs(p)
                s = fixed.pairs(prev, p) if prev is not None else np.zeros((0, 2), int)
                collisions = {
                    k: dict(
                        pairs=len(pairs),
                        regions=(
                            problems(
                                regions if k != "live" else labels(v[t2].mean(1), j),
                                pairs,
                            )
                            if len(pairs)
                            else {}
                        ),
                        ids=pairs[:30].tolist(),
                    )
                    for k, pairs in [("fixed", a), ("live", b), ("sweep", s)]
                }
                if len(a) + len(b) + len(s):
                    bad += 1
                parts = cut.measure(p)
                contact = floor_contact(v, p, t, regions, scale)
                motion, strain, travel = tracks.add(f, p, jp, rot)
                row = dict(
                    frame=f,
                    signature=signals(rig, jp, rot),
                    axes=axes(jp),
                    parts=parts,
                    ground=contact,
                    regions=motion,
                    contacts=collisions,
                    changed=changed,
                )
                info["frames"].append(row)
                if video:
                    movie.add(f, p, row, strain, travel)
                prev = p
                if (
                    f in (start, 43, 100, end)
                    or f % 25 == 0
                    or len(s) + len(a) + len(b)
                ):
                    print(
                        SUBJECT.stem,
                        master,
                        level,
                        f,
                        round(contact["litres"], 3),
                        round((contact["litres"] / sum(ref.values()) - 1) * 100, 2),
                        len(a),
                        len(b),
                        len(s),
                        round(monotonic() - tic, 2),
                        flush=True,
                    )
        finally:
            if video:
                movie.close()
    info.update(seconds=round(monotonic() - tic, 2), failed=bad)
    write(root / "frames.json", info)
    print(label, bad, len(info["frames"]), info["seconds"], flush=True)
    if gate and bad:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--start", type=int, default=1)
    cli.add_argument("--end", type=int, default=145)
    cli.add_argument("--video", action="store_true")
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
