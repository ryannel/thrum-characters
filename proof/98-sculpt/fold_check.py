"""Independently exercise the hinge depth and strain controls on a reloaded file."""

import argparse
import time
import numpy as np
from target import SUBJECT, read, HOME, write, digest
from inspect_master import open_file, bpy, evaluated
from fold_layer import LAYER
from studio import save, render, board
from hinges import JOINTS
from harness.contact import crossings
from harness.surface import ratio


def control(body, key, x):
    mod = body.modifiers[LAYER]
    item = mod.node_group.interface.items_tree[key]
    if hasattr(mod, "properties"):
        mod.properties.inputs[item.identifier]["value"] = float(x)
    else:
        mod[item.identifier] = float(x)
    body.update_tag()


def patch(t, keep):
    local = t[keep[t].any(1)]
    idx, inv = np.unique(local.ravel(), return_inverse=True)
    return idx, inv.reshape(local.shape)


def run(label, level, frames):
    t0 = time.monotonic()
    out = HOME / label
    cfg = read(out / "master.json")["folds"]
    body, rig = open_file(out)
    src = HOME / cfg["source"]
    shift = np.array([0.0, -np.load(src / "level0.npz")["v"][:, 1].min(), 0.0])
    centres = {
        k: (p[0] + shift) * 1.0e3 for k, p in np.load(src / "joints.npz").items()
    }
    assert body.data.uv_layers.active.name == "SurfaceUV"
    assert bpy.data.images["Joint traces · signed height"].packed_file is not None
    body.modifiers["Sculpt detail"].levels = level
    control(body, "Depth", 0.0)
    v, t, r = evaluated(1)
    t = t[r == 0]
    near = {}
    d = np.full(len(v), np.inf)
    for k, *_ in JOINTS:
        dist = np.linalg.norm(v - centres[k], axis=1)
        near[k] = patch(t, dist < 204.0)
        d = np.minimum(d, dist)
    records = {}
    plates = {k: [] for k, *_ in JOINTS}
    for frame in frames:
        control(body, "Depth", 0.0)
        flat = evaluated(frame, False)
        control(body, "Response", 0.0)
        control(body, "Depth", cfg["gain"])
        fixed = evaluated(frame, False)
        control(body, "Response", cfg["response"])
        live = evaluated(frame, False)
        mag = np.linalg.norm(live - flat, axis=1)
        neutral = np.linalg.norm(fixed - flat, axis=1)
        leak = float(mag[d > 125].max())
        if leak > 0.0002 or mag.max() > 0.35 * cfg["gain"]:
            raise ValueError(f"Unbounded atlas displacement {leak} {mag.max()}")
        row = dict(max_mm=float(mag.max()), outside_mm=leak, parts={})
        for k, *_ in JOINTS:
            ids, tri = near[k]
            sign = -1 if k.startswith("Left") else 1
            rest = v[ids] - centres[k]
            crop = np.linalg.norm(rest, axis=1) < 88.0
            src, target = rest[crop], flat[ids[crop]]
            u, _, vh = np.linalg.svd((target - target.mean(0)).T @ (src - src.mean(0)))
            R = u @ vh
            assert np.linalg.det(R) > 0.0
            focus = target.mean(0) - R @ src.mean(0)
            count = len(crossings(live[ids] * 0.001, tri))
            minimum = ratio(flat[ids], live[ids], tri).min()
            if count or minimum < 0.46:
                raise ValueError(f"Local collision {k} {frame} {count} {minimum}")
            info = row["parts"][k] = dict(
                contacts=int(count), minimum=float(minimum), sides={}
            )
            pair = []
            for side, direction in (("front", 1), ("rear", -1)):
                valid = (
                    (rest[:, 2] * direction > 0)
                    & (neutral[ids] > 0.007)
                    & (np.linalg.norm(rest, axis=1) <= d[ids] + 1.0e-3)
                )
                sel = ids[valid]
                factor = mag[sel] / neutral[sel]
                if not len(sel):
                    chart = cfg["charts"][f"{side}/{k}"]
                    if chart["traces"] or any(chart["range_mm"]):
                        raise ValueError(f"No measured motion on {k} {side}")
                    # An unsupported camera side must be reported explicitly.
                    # Never invent a crease or count it as a tested response.
                    info["sides"][side] = dict(count=0, ratio=None, reason="no traces")
                    continue
                delta = abs(mag[sel] - neutral[sel])
                info["sides"][side] = dict(
                    count=int(len(sel)),
                    ratio=float(np.median(factor)),
                    max_mm=float(mag[sel].max()),
                    response_mm=float(delta.max()),
                )
            leg = "Leg" in k
            for y, tilt in [(0 if leg else 170, -37), (166 if leg else 2, 35)]:
                for p in (flat, live):
                    view = (p[ids] - focus) @ R
                    pair.append(
                        render(
                            view,
                            tri,
                            (0, 0, 0),
                            yaw=y + sign * 7,
                            light=tilt,
                            up=54,
                            span=157 if leg else 130,
                            size=(488, 488),
                        )
                    )
            plates[k].append(pair)
        records[str(frame)] = row
        print(
            "frame",
            frame,
            round(row["max_mm"], 4),
            round(leak, 6),
            {
                k: [
                    round(s["ratio"], 3) if s["count"] else None
                    for s in a["sides"].values()
                ]
                for k, a in row["parts"].items()
            },
            flush=True,
        )
    for k, pairs in plates.items():
        dest = out / (f"check-{level}-{k}.jpg")
        save(
            board(
                pairs,
                ["Plain", "With relief"] * 2,
                title=f"{SUBJECT.title}        •        {k}    ·    L{level}    ·    frames {', '.join(map(str, frames))}",
            ),
            dest,
        )
    elapsed = time.monotonic() - t0
    write(
        out / ("folds-L" + str(level) + ".json"),
        dict(master=digest(out / SUBJECT.blend), frames=records, seconds=elapsed),
    )
    print("seconds", elapsed, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=4)
    cli.add_argument("--frames", nargs="+", type=int, default=[1, 43, 97])
    run(**vars(cli.parse_args()))
