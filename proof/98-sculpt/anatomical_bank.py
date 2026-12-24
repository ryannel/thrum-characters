"""Bind two public Blender Studio reference maquettes to the welded recipient.

All guide coordinates below are for the unmodified public library normalized to
1.710 m. They are never adjusted using a subject, frame, crop or holdout.
"""

import argparse
import time
import numpy as np
from target import HOME, digest, read, write
from library import ASSETS
from base import normals, catmull, ramp
from harness.anatomical import correspond, transport
from harness.space import rig_data
from harness.surface import body_quads, adjacency
from harness.fair import projected, patch, intrinsic
from harness.infill import clearance
from multires import limit
from studio import surface_normals
from bind import load
from relief import instrument


def reference(name):
    if name == "female":
        spine = [
            (0, 930, 4),
            (0, 1049, 31),
            (0, 1166, 28),
            (0, 1290, 5),
            (0, 1441, 6),
            (0, 1507, 26),
            (0, 1709, 23),
        ]
        hemi = [
            (65, 1401, -4),
            (167, 1351, -3),
            (246, 1110, -33),
            (351, 896, 26),
            (396, 812, 59),
        ]
        leg = [(103, 884, -4), (110, 481, -9), (129, 74, -49), (154, 24, 78)]
    elif name == "male":
        spine = [
            (0, 951, 6),
            (0, 1068, 14),
            (0, 1177, 15),
            (0, 1296, 6),
            (0, 1447, 9),
            (0, 1502, 18),
            (0, 1709, 21),
        ]
        hemi = [
            (73, 1406, 0),
            (179, 1349, -5),
            (283, 1124, -12),
            (378, 897, 56),
            (404, 816, 107),
        ]
        leg = [(99, 894, 14), (132, 487, -10), (179, 74, -65), (217, 24, 66)]
    else:
        raise ValueError("Check guide")
    out = {}

    def add(prefix, names, points, sign):
        a = np.array(points, dtype=float) * np.array([0.001 * sign, 0.001, 0.001])
        for i, k in enumerate(names):
            out[prefix + k] = a[i : i + 2]

    add("", ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"], spine, 1)
    for prefix, sign in [("Left", 1), ("Right", -1)]:
        add(prefix, ["Shoulder", "Arm", "ForeArm", "Hand"], hemi, sign)
        add(prefix, ["UpLeg", "Leg", "Foot"], leg, sign)
    return out


def weights(level):
    names, _, _, skin, _ = rig_data()
    keep = list(reference("female"))
    w = np.zeros((len(skin), len(keep)))
    for i, k in enumerate(names[: skin.shape[1]]):
        if "Hand" in k:
            k = k.split("Hand")[0] + "Hand"
        if "ToeBase" in k:
            k = k.replace("ToeBase", "Foot")
        if k not in keep:
            raise ValueError(k)
        w[:, keep.index(k)] += skin[:, i]
    q = body_quads()
    for _ in range(level):
        op, q = catmull(len(w), q)
        w = op @ w
    return q, keep, w


def zones(v, q, w, names, joints, visible):
    size = np.ptp(v[:, 1]) / 1.710
    y = v[:, 1]

    def group(*short):
        return w[
            :,
            [
                i
                for i, k in enumerate(names)
                if k.removeprefix("Left").removeprefix("Right") in short
            ],
        ].sum(1)

    def distance(label):
        return (
            np.minimum.reduce(
                [
                    np.linalg.norm(v - joints[s + label][0], axis=1)
                    for s in ("Left", "Right")
                ]
            )
            / size
        )

    knee = distance("Leg")
    elbow = distance("ForeArm")
    foot = distance("Foot")
    shoulder = distance("Arm")
    ankle_y = np.mean([joints[s + "Foot"][0, 1] for s in ("Left", "Right")])
    hips = joints["Hips"][0, 1]
    neck = joints["Neck"][0, 1]
    spine = joints["Spine2"][0, 1]
    legs = (
        group("Leg", "UpLeg", "Foot")
        * ramp(0.68, 0.42, (y - ankle_y) / (hips - ankle_y))
        * ramp(-0.030, 0.014, (y - ankle_y) / size)
    )
    knees = ramp(0.169, 0.100, knee)
    ankle = ramp(0.18, 0.093, foot)
    arm = (
        group("Arm", "ForeArm")
        * ramp(0.024, 0.098, distance("Hand"))
        * ramp(0.03, 0.126, shoulder)
    )
    elbows = ramp(0.132, 0.082, elbow)
    upper = (
        group("Spine2", "Spine1", "Neck", "Head", "Shoulder", "Arm", "Spine")
        * ramp(-0.179, -0.022, (y - spine) / size)
        * ramp(0.066, 0.010, (y - neck) / size)
    )
    throat = group("Neck", "Head") * ramp(0.066, 0.014, (y - neck) / size)
    n = normals(v, q)
    front = ramp(-0.22, 0.28, n[:, 2])
    active = np.column_stack(
        [
            legs * knees,
            legs * (1 - knees) * ankle,
            legs * (1 - knees) * (1 - ankle),
            arm * elbows,
            arm * (1 - elbows),
            upper * front * (1 - throat) * ramp(-0.006, 0.082, (y - spine) / size),
            upper * (1 - front) * (1 - throat),
            upper * throat,
        ]
    )
    active /= np.maximum(1.0, active.sum(1, keepdims=True))
    active *= visible[:, None]
    return active


REGIONS = ("knee", "ankle", "shin", "elbow", "arm", "collar", "back", "neck")


def base(source, level):
    src = HOME / source
    z = np.load(src / f"level{level}.npz")
    q, names, w = weights(level)
    if not np.array_equal(q, z["q"]):
        raise ValueError("Rig mismatch")
    v = limit(z["v"], q)
    rig = dict(np.load(src / "joints.npz"))
    model, x = load()
    obs = instrument(model, x)
    seed = projected(v, q, obs, "exclude") > 0.14
    empty = intrinsic(v, q, seed, 0.034)
    freedom = ramp(0.002, 0.030, empty)
    active = zones(v, q, w, names, rig, freedom)
    idx, sub = patch(q, active.max(1), 5)
    y = v[idx]
    face = normals(y, sub)
    safe = clearance(y, face, active[idx].sum(1), adjacency(sub, len(y))[2], 0.013)
    return idx, sub, y, w[idx], names, rig, active[idx] * safe[:, None]


def donor(name):
    path = ASSETS / ("studio-" + name + ".npz")
    data = np.load(path)
    v = data["v3"].astype(float)
    v *= 1.71 / np.ptp(v[:, 1])
    f = data["t3"]
    return v, surface_normals(v, f), digest(path)


def run(
    label,
    source="fairshape",
    level=2,
    profiles=("female", "male"),
    widths=(66.0, 38.0, 23.0),
    steps=5,
    pre=25.0,
):
    started = time.monotonic()
    out, src = HOME / label, HOME / source
    out.mkdir(exist_ok=True, parents=True)
    stats = dict(
        source=source,
        level=level,
        fingerprint=read(HOME / "lock.json")["fingerprint"],
        parent=digest(src / f"level{level}.npz"),
        rig=digest(src / "joints.npz"),
        library=digest(ASSETS / "human-base.blend"),
        widths=widths,
        pre=pre,
        steps=steps,
        regions=REGIONS,
        guides={},
    )
    idx, q, v, w, names, rig, area = base(source, level)
    print("sites", len(idx), "usable", int((area.sum(1) > 0.25).sum()), flush=True)
    np.savez(out / "regions.npz", idx=idx, q=q, v=v, area=area)
    stats["sha256"] = digest(out / "regions.npz")
    size = np.ptp(np.load(src / f"level{level}.npz")["v"][:, 1]) / 1.71
    for name in profiles:
        solid, sn, signature = donor(name)
        mark = {k: p * size for k, p in reference(name).items()}
        seed = transport(v, names, w, rig, mark)
        result = correspond(
            v, q, seed, solid * size, sn, np.array(widths) * 0.001, steps, pre * 0.001
        )
        file = out / (name + ".npz")
        np.savez(
            file, aligned=result.aligned, offset=result.gap, conf=result.confidence
        )
        amounts = []
        for i, key in enumerate(REGIONS):
            valid = area[:, i] > 0.3
            if not valid.any():
                raise ValueError("Missing zone " + key)
            amounts.append(
                [
                    round(float(np.mean(result.confidence[valid])), 3),
                    round(float(np.median(abs(result.gap[valid])) * 1000), 2),
                ]
            )
        print(
            name, result.log, amounts, round(time.monotonic() - started, 2), flush=True
        )
        stats["guides"][name] = dict(
            source=signature,
            artifact=digest(file),
            guide={k: (p * 1000).round(3).tolist() for k, p in mark.items()},
            log=result.log,
            reliability=amounts,
        )
    stats["seconds"] = time.monotonic() - started
    write(out / "anatomy.json", stats)
    print("seconds", stats["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--source", default="fairshape")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument(
        "--profiles", nargs="+", default=["female", "male"], choices=("female", "male")
    )
    cli.add_argument("--widths", nargs="+", type=float, default=[66.0, 38.0, 23.0])
    cli.add_argument("--steps", type=int, default=5)
    cli.add_argument("--pre", type=float, default=25.0)
    run(**vars(cli.parse_args()))
