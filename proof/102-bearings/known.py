"""Known view and material controls on a reloaded expression. Offline only."""

import argparse
from time import monotonic
from pathlib import Path
import numpy as np
from correspond import BASE, ORDER, valid, write, read, checksum, signature
from registered import performance
from outline_run import calibration
from inspection.projection import directions, unit
from raster import raster, interp
from studio import image
from dataclasses import replace
from target import SUBJECT


# All points in this experiment remain in native-capture pixel coordinates.
def scaled(c, div):
    return replace(
        c,
        center=(c.center + 0.5) / div - 0.5,
        size=(np.asarray(c.size) // div).astype(int),
        focal=c.focal / div,
    )


def front(v, t, cam):
    return raster(cam.project(v), t, *[int(j) for j in cam.size])


def render(v, t, part, n, camera, light, *, divisor=2):
    c = scaled(camera, divisor)
    hit, b, z = front(v, t, c)
    visible = hit >= 0
    normal = unit(interp(n, t, hit, b) @ c.R.T.astype("f")).astype("f")
    normal[~visible] = 0
    swatch = np.float32(
        [
            [0.0, 0.0, 0.0],
            [0.69, 0.41, 0.29],
            [0.85, 0.88, 0.86],
            [0.17, 0.23, 0.15],
            [0.027, 0.023, 0.02],
            [0.91, 0.85, 0.66],
            [0.91, 0.85, 0.66],
            [0.47, 0.12, 0.11],
            [0.53, 0.21, 0.17],
        ]
    )
    base = swatch[part[hit]]
    return image((hit, b, z, normal, c.focal), light=light, base=base)


def load_geometry(master, setting, mode, level, action="smile"):
    info, cal = calibration(setting)
    _, pose = next(performance(master, [action], level))
    if info["actor"].lower() != SUBJECT.stem.lower():
        raise ValueError("Check geometry subject")
    args = dict(
        asset=pose.sha,
        actor=SUBJECT.stem,
        master=master,
        setting=setting,
        lenses=signature(info["calibration"][mode]),
        mode=mode,
        level=level,
    )
    if action != "smile":
        args["action"] = action
    return pose, cal[mode], args


def extended(cams):
    from face_angles import recorded

    _, _, base = recorded("angles")
    return dict(cams, left45=base["left45"])


def run(
    tag,
    master="contour3",
    setting="origin2",
    mode="individual",
    level=2,
    neutral=False,
    action="smile",
):
    begin = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    if neutral and action != "smile":
        raise ValueError("Choose either neutral or an action")
    pose, cams, identity = load_geometry(master, setting, mode, level, action)
    v = pose.neutral if neutral else pose.action
    n = directions(v, pose.tri)
    frames = {}
    lights = {}
    cams = extended(cams)
    for i, k in enumerate((*ORDER, "left45")):
        lights[k] = (-38, -21, -9, 22, -54, 16)[i]
        pic = render(v, pose.tri, pose.part, n, cams[k], lights[k])
        p = out / (k + ".png")
        pic.save(p)
        frames[k] = checksum(p)
    elapsed = round(monotonic() - begin, 2)
    write(
        out / "control.json",
        dict(
            known=True,
            identity=identity,
            neutral=neutral,
            frames=frames,
            lights=lights,
            seconds=elapsed,
        ),
    )
    print(tag, elapsed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="contour3")
    cli.add_argument("--setting", default="origin2")
    cli.add_argument("--mode", default="individual")
    cli.add_argument("--level", type=int, choices=(0, 1, 2), default=2)
    cli.add_argument("--neutral", action="store_true")
    cli.add_argument(
        "--action", choices=("smile", "aa", "ee", "bite", "labial"), default="smile"
    )
    run(**vars(cli.parse_args()))
