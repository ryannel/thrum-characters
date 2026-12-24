"""Neutral-camera registration for a set of expression-only secondary portraits.

No signed-off anatomy is refit to estimate a camera. Each action can receive a
small image-plane correction based on off-mouth texture. Profiles use outlines.
"""

from dataclasses import asdict
import argparse, hashlib, json
from time import monotonic
import numpy as np
from cache100 import verify, valid, proof
from target import HOME, read, write
from targets100 import camera, load, source
from details import window
from likeness import reload, power
from rotation_set import name, REST, layout, STATES, HELD
from harness.stage import Lens, apply, rigid
from harness.silhouette_motion import bone_frame
from harness.cranial import refine_camera
from harness.portrait import calibration, frame

PROFILES = ("left", "right")


def calibrate(label, src="response"):
    tick = monotonic()
    out = HOME / valid(label)
    args, data, front = load(src)
    v = data["v"] * 0.001
    group = reload(v, HOME / args["lens"])
    records = {}
    for k in ("front", *REST):
        W = window(k)
        if k not in group:
            pupil = (
                np.linalg.norm(data["marks"][473] - data["marks"][468])
                * float(data["pitch"])
                * 0.001
            )
            record = calibration(k, v, W, pupil)
            group[k] = frame(k, record, W, group["front"].pivot)
            refine_camera(group[k], v, data["q"], power(v), steps=7)
        lens = camera(group[k], W["box"], W["size"], v)
        rest = REST.get(k, args["rest"])
        if list(W["size"]) != verify(rest)["size"]:
            raise ValueError(f"{k} camera mismatch")
        if (
            k == "front"
            and abs(lens.project(v * 1e3) - front.project(v * 1e3)).max() > 1e-4
        ):
            raise ValueError("Check prior camera")
        z = lens.project(data["limit"][[294, 747]])
        physical = float((1 - z[0, 2] * lens.inverse) / lens.focal)
        print(
            k,
            group[k].camera[0][3:6].round(2),
            z[:, :2].round().astype(int).tolist(),
            round(physical, 4),
            flush=True,
        )
        records[k] = dict(
            lens={i: np.asarray(p).tolist() for i, p in asdict(lens).items()},
            pitch=physical,
            rest=rest,
            photo=verify(rest)["sha"],
            pixel=group[k].camera[0].tolist(),
        )
    write(
        out / "cameras.json",
        dict(
            records=records,
            src=src,
            basis=args["basis"],
            seconds=round(monotonic() - tick, 3),
        ),
    )


def recorded(label="angles"):
    spec = read(HOME / valid(label) / "cameras.json")
    args, data, front = load(spec["src"])
    if args["basis"] != spec["basis"]:
        raise ValueError("Control rig changed")
    cameras = {
        k: Lens(**{a: np.asarray(v) for a, v in row["lens"].items()})
        for k, row in spec["records"].items()
    }
    return spec, data, cameras


def register(action, k, spec, data, lens):
    entry = spec["records"][k]
    ref = entry["rest"]
    key = name(action, k)
    if (
        verify(ref)["sha"] != entry["photo"]
        or verify(ref)["size"] != verify(key)["size"]
    ):
        raise ValueError("Changed portrait")
    pitch = entry["pitch"]
    if k in PROFILES:
        neutral, live = [np.array(proof(x)) for x in (ref, key)]
        uv = lens.project(data["limit"])
        if k == "left":
            R = np.array([[-1.0, 0.0, neutral.shape[1] - 1], [0.0, 1.0, 0.0]])
            uv[:, :2] = apply(R, uv[:, :2])
            neutral = neutral[:, ::-1].copy()
            live = live[:, ::-1].copy()
        mat, stats = bone_frame(neutral, live, uv[133], uv[294], pitch)
        if k == "left":
            m = np.vstack([R, [0, 0, 1]])
            mat = (m @ np.vstack([mat, [0, 0, 1]]) @ m)[:2]
            stats["warp"] = mat.tolist()
    else:
        neutral, marks, _ = source(ref)
        live, next_marks, _ = source(key)
        mat, stats = rigid(neutral, live, marks, next_marks)
        xy = apply(mat, next_marks)
        stats["marks"] = xy.tolist()
        stats["neutral"] = marks.tolist()
        delta = (xy - marks) * pitch
        stats["delta"] = delta.tolist()
    return dict(
        stats,
        action=action,
        view=k,
        key=key,
        ref=ref,
        sha=verify(key)["sha"],
        parent=entry["photo"],
        pitch=pitch,
    )


def fingerprint(spec):
    """Camera identity excludes wall-clock timing."""
    fields = {k: spec[k] for k in ("records", "src", "basis")}
    return hashlib.sha256(
        json.dumps(fields, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def bearings(action, subset, check):
    held = HELD.get(action, "left45")
    allowed = layout(action)
    for k in subset or allowed:
        if k not in allowed:
            raise ValueError(f"Unknown bearing {action}/{k}")
        if (k == held) == check:
            yield k


def record(label, actions, subset=None, check=False):
    spec, data, cams = recorded(label)
    out = HOME / label
    for action in actions:
        for k in bearings(action, subset, check):
            tick = monotonic()
            key = name(action, k)
            try:
                row = register(action, k, spec, data, cams[k])
            except ValueError as exc:
                if not str(exc).startswith(
                    (
                        "Reframe or solve this as a separate camera",
                        "Profile bearing changed",
                        "Insufficient profile texture",
                        "Missing landmarks ",
                    )
                ):
                    raise
                ref = spec["records"][k]["rest"]
                row = dict(
                    action=action,
                    view=k,
                    key=key,
                    ref=ref,
                    sha=verify(key)["sha"],
                    parent=verify(ref)["sha"],
                    rejected=str(exc),
                )
            row.update(
                seconds=round(monotonic() - tick, 3),
                held=check,
                cameras=fingerprint(spec),
            )
            file = out / ("reserve" if check else "training") / (row["key"] + ".json")
            write(file, row)
            if "rejected" in row:
                print(key, "rejected", row["rejected"], flush=True)
                continue
            print(
                row["key"],
                row["flow"],
                np.round(row["residual_px"], 1),
                np.round(row["warp"], 3).ravel(),
                row["seconds"],
                flush=True,
            )


def observed(label, action, subset=None, check=False):
    out = HOME / valid(label)
    sig = fingerprint(read(out / "cameras.json"))
    result = {}
    for k in bearings(action, subset, check):
        key = name(action, k)
        file = out / ("reserve" if check else "training") / (key + ".json")
        row = read(file)
        if (
            row["key"] != key
            or row["cameras"] != sig
            or row["view"] != k
            or row["action"] != action
            or row["held"] != check
            or verify(row["ref"])["sha"] != row["parent"]
            or verify(key)["sha"] != row["sha"]
        ):
            raise ValueError(f"Unverified record {key}")
        if "rejected" not in row:
            result[k] = row
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", default="angles")
    cli.add_argument("--calibrate", action="store_true")
    cli.add_argument("--actions", nargs="+", choices=list(STATES))
    cli.add_argument("--subset", nargs="+", choices=["front", *REST])
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.calibrate:
        calibrate(args.label)
    if args.actions:
        record(args.label, args.actions, args.subset, args.check)
