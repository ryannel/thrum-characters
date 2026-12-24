"""Head alternatives using vector differential edits and shared internal motion."""

from target import HOME, read, write
from likeness import reload, check, power
from harness.patch import subset
from harness.surface import ratio
from harness.differential import VectorFit
from harness.contact import crossings, relax
from harness.cranial import landmarks
from cranium import motion_region, prior, facial_sensors, probe
from conform import mirror, LID, islands
from lip_rings import BOOTH
from base import triangles, ramp, catmull
from multires import limit
import numpy as np
from scipy.spatial import cKDTree
import time
import shutil
import argparse


def run(
    label,
    weight,
    source="cap",
    lenses="lenses",
    levels=0,
    couple=0.095,
    support=0.0035,
    steps=9,
    calibrate=False,
):
    t = time.monotonic()
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    spec = dict(
        weight=weight,
        levels=levels,
        coupling=couple,
        support=support,
        source=read(HOME / "lock.json")["fingerprint"],
    )
    data = np.load(HOME / lenses / "initial.npz")
    v, q = data["v"], data["q"]
    cams = reload(v, HOME / lenses)
    raw = np.load(HOME / source / "level0.npz")
    skin = motion_region(v, q)
    free = power(v)
    # Keep landmarks anchored without leaving tight rings behind at the eyes or mouth.
    ix = np.r_[LID, mirror()[LID], BOOTH[0][2], BOOTH[1][2]]
    aperture = cKDTree(v[ix]).query(v)[0]
    tags = landmarks()[:, 0].astype(int)
    pin = np.zeros(len(v))
    pin[tags] = 0.11
    pin[ix] = 0.036
    pin[747] = 0.22
    clean = free * ramp(0.092, 0.123, v[:, 2]) * ramp(0.071, 0.058, abs(v[:, 0]))
    skin = np.maximum(skin, 0.53 * clean * ramp(0.001, 0.006, aperture))
    f, ft, tag = islands()
    skin[np.unique(f[np.isin(tag, [1, 3, 6])])] = 0.0
    # Estimate ear placement from profile evidence first. The same turn images
    # can disagree by centimetres on the ear, so rely on the connected surface
    # for the remaining high-frequency shape in that region.
    anchor = HOME / lenses / "ears.json"
    if anchor.exists() and (r := read(anchor)).get("paired"):
        from harness.profile_anchor import supported

        local = supported(v, r["fitted"])
        skin *= 1 - 0.76 * local
        free *= 1 - 0.51 * local
        spec["profile_alignment"] = r["fitted"]
    spec["coarse"] = check(v, q, cams, "start")
    for i in range(levels + 1):
        layer = np.load(HOME / source / f"level{i}.npz")
        if i:
            op, q = catmull(len(v), q)
            rest = op @ v
            free = op @ free
            skin = op @ skin
            clean = op @ clean
            pin = op @ pin
            v = rest + layer["delta"]
        else:
            rest = raw["v"] - raw["delta"]
        idx, quad = subset(q, v[:, 1] > v[747, 1] - 0.077, 1)
        original = v[idx].copy()
        vf = VectorFit(original, quad, free[idx], skin[idx], length=support / (1.5**i))
        measured = facial_sensors(cams, original, quad)
        hint = None
        if weight and not i:
            z = prior(original, quad, cams["front"], HOME / lenses, v[294])
            hint = (z, clean[idx] * weight * vf.area / 0.010**2)
        logs = []
        options = dict(
            radius=[0.029, 0.012, 0.006][i],
            range_gain=[0.39, 0.18, 0.08][i],
            edge=0.089 / (2**i),
            bend=0.016,
            couple=couple,
            keep=0.069,
            max_displacement=0.013 / (2**i),
        )
        for it in range([steps, 5, 3][i]):
            logs.append(
                vf.step(measured, (np.zeros_like(original), pin[idx]), hint, **options)
            )
            if calibrate and i == 0 and it in (4, 8):
                from harness.cranial import refine_camera

                v[idx] = original + vf.shift
                for item in cams.values():
                    refine_camera(item, v, q, free, steps=4)
                measured = facial_sensors(cams, original, quad)
        v[idx] = original + vf.shift
        before = len(crossings(v[idx], triangles(quad)))
        if before:
            v[idx], trace = relax(v[idx], quad, protected=free[idx] < 0.05)
        minimum = float(ratio(original, v[idx], triangles(quad)).min())
        contact = len(crossings(limit(v[idx], quad), triangles(quad)))
        report = dict(
            minimum=minimum,
            raw=before,
            contact=contact,
            steps=logs,
            seconds=round(time.monotonic() - t, 2),
        )
        print(i, round(minimum, 3), before, contact, report["seconds"], "s", flush=True)
        if i == 0 or i == levels:
            report["metrics"] = check(v, q, cams, f"level{i}")
            if calibrate:
                report["fixed"] = check(v, q, reload(data["v"], HOME / lenses), "same")
            probe(out, v, q, f"post{i}")
        spec[f"level{i}"] = report
        np.savez(out / f"level{i}.npz", v=v, q=q, free=free, delta=v - rest)
        write(out / "cranium.json", spec)
    shutil.copyfile(HOME / source / "joints.npz", out / "joints.npz")
    print("seconds", time.monotonic() - t)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--weight", type=float, default=0.0)
    cli.add_argument("--levels", type=int, default=0)
    cli.add_argument("--source", default="cap")
    cli.add_argument("--lenses", default="lenses")
    cli.add_argument("--couple", type=float, default=0.095)
    cli.add_argument("--support", type=float, default=0.0035)
    cli.add_argument("--steps", type=int, default=9)
    cli.add_argument("--calibrate", action="store_true")
    args = cli.parse_args()
    run(**vars(args))
