"""Neutral arch calibration from the observed leading edges of the incisors."""

import argparse
import time
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.spatial.transform import Rotation
from cache100 import valid, proof
from target import HOME, SUBJECT, write, read, digest
from targets100 import load
from bite100 import dental_change
from harness.incisors import observe
from master import AXES, axes, write_coords
from canthus100 import shape
from inspect_master import open_file, bpy


def measure(args, raw):
    return {
        key: observe(
            np.array(proof(row["key"])),
            np.array(row["warp"]),
            raw["marks"],
            np.array(row["change"]),
            raw["pitch"],
        )
        for key, row in args["actions"].items()
    }


def model(args, raw, cam, measured, tip=2.2, setback=0.39, tongue=0.40):
    """Match the clearest exposed upper edge relative to the rest mouth.

    The lower edge constrains hinge angle, with a closed-bite prior when
    no gap is discernible. All movement of either arch is rigid.
    """
    oral = np.load(HOME / args["src"] / "oral.npz")
    basis = oral["basis"]
    pivot = oral["pivot"] * 1.0e3
    lower = oral["Teeth__low"].astype(bool)
    u = oral["Teeth__base"] * 1.0e3
    lip = raw["limit"][[474, 493]].mean(0)
    mark = cam.project(lip)

    def xy(x):
        return (cam.project(x)[:, :2] - mark[:2]) * raw["pitch"]

    up = u[~lower]
    lo = u[lower]
    center = lip.copy()
    center[2] = up[:, 2].max()

    def change(v, drop):
        return dental_change(v, drop, -setback * drop, tip * drop, center)

    def upper(drop):
        points = xy(up + change(up, drop))
        return float(np.percentile(points[np.abs(points[:, 0]) < 5.0, 1], 99.2))

    def lower_edge(t, drop):
        R = Rotation.from_rotvec(basis[0] * float(oral["angle"]) * t).as_matrix()
        p = (lo + change(lo, drop) - pivot) @ R.T + pivot + 1.0e3 * oral["glide"][0] * t
        x = xy(p)
        return float(np.percentile(x[np.abs(x[:, 0]) < 5.0, 1], 0.8))

    def score(row):
        return (
            row["upper"]["support"]
            * row["upper"]["brightness"]
            * min(12.0, row["aperture"])
        )

    candidates = [(key, row) for key, row in measured.items() if "upper" in row]
    if not candidates:
        raise ValueError("No visible upper incisors")
    pick, ref = max(candidates, key=lambda x: score(x[1]))
    goal = ref["upper"]["mm"]
    drop = brentq(lambda d: upper(d) - goal, -2.0, 6.5)
    info = dict(
        alignment=pick,
        center=center.tolist(),
        drop=drop,
        tip=tip * drop,
        setback=setback * drop,
        tongue=tongue * drop,
        before=upper(0.0),
        after=upper(drop),
        lower=lower_edge(0.0, drop),
        opened=lower_edge(1.0, drop),
        observations=measured,
        controls={},
    )
    for key, row in candidates:
        if "lower" in row:
            target = row["lower"]["mm"]
        elif row.get("close"):
            target = upper(drop) + 0.16
        else:
            continue

        def penalty(t):
            return abs(lower_edge(t, drop) - target)

        fit = minimize_scalar(penalty, bounds=(0.0, 1.0), method="bounded")
        if not fit.success or fit.fun > 3.0:
            raise ValueError(f"No supported hinge travel for {key}")
        info["controls"][key] = dict(
            jawOpen=float(fit.x),
            lower_mm=lower_edge(fit.x, drop),
            error_mm=fit.fun,
            saturated=bool(fit.x > 0.999),
        )
    return info


def install(bite):
    d = bpy.data.objects["Teeth"]
    t = bpy.data.objects["Tongue"]
    v = shape(d.data.vertices) @ AXES * 1.0e3
    shift = dental_change(
        v,
        bite["drop"],
        -bite["setback"],
        bite["tip"],
        np.array(bite["center"]) - [0, bite["ground"], 0],
    )
    write_coords(d.data.vertices, axes((v + shift) * 0.001))
    d["arch"] = (
        "Parametric arches placed from visible central incisors. The rear dentition remains inferred."
    )
    d.data.update()
    offset = axes(np.array([0.0, -bite["tongue"] * 0.001, 0.0]))
    for key in t.data.shape_keys.key_blocks:
        write_coords(key.data, shape(key.data) + offset)
    write_coords(t.data.vertices, shape(t.data.vertices) + offset)
    t.data.shape_keys.update_tag()
    t.data.update()
    return v + shift


def run(label, src="response", tip=2.2, setback=0.39, tongue=0.4):
    start = time.monotonic()
    args, raw, cam = load(src)
    base = HOME / args["master"]
    out = HOME / valid(label)
    if base == out or label == src:
        raise ValueError("Choose a separate master")
    if not (0 <= tip <= 3.5 and 0 <= setback <= 1 and 0 <= tongue <= 1):
        raise ValueError("Check dental fit range")
    measurements = measure(args, raw)
    bite = model(args, raw, cam, measurements, tip, setback, tongue)
    bite.update(ground=float(raw["ground"]), source=src, parent=args["file"])
    print(
        {k: x for k, x in bite.items() if k not in ("observations", "parent")},
        flush=True,
    )
    open_file(base)
    before = install(bite)
    out.mkdir(exist_ok=True, parents=True)
    file = out / SUBJECT.blend
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    report = read(base / "master.json")
    bite["seconds"] = round(time.monotonic() - start, 3)
    report["bite"] = bite
    report["sha256"] = digest(file)
    write(out / "master.json", report)
    open_file(out)
    recovered = shape(bpy.data.objects["Teeth"].data.vertices) @ AXES * 1.0e3
    if np.max(abs(recovered - before)) > 0.0005:
        raise ValueError("Arch changed on disk")
    print("Bite", label, round(bite["drop"], 2), bite["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--src", default="response")
    cli.add_argument("--tip", type=float, default=2.2)
    cli.add_argument("--setback", type=float, default=0.39)
    cli.add_argument("--tongue", type=float, default=0.4)
    run(**vars(cli.parse_args()))
