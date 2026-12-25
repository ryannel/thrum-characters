"""Fictional clay portraits for a controlled test of the image instruments.

A local render and byte-for-byte verification only. No provider imports.
"""

import argparse
from io import BytesIO
from time import monotonic
import numpy as np
from correspond import BASE, ORDER, checksum, read, valid, write
from cache100 import exact
from known import render, directions, load_geometry

SETS = ("still", "open", "grin", "opposite", "close")
LIGHT = dict(zip(ORDER, (-38, -21, -9, 22, -54)))
SHAPE = (2048, 2560)


def key(state, view):
    if state not in SETS or view not in ORDER:
        raise ValueError("Check synthetic image")
    return "probe_" + state + "_" + view


def crop(view, v, pose):
    # A proposal on the known geometry only, roughly from chin to eyes.
    center = view.project(v[np.unique(pose.tri[pose.part == 5])].mean(0))[:2]
    side = np.array(SHAPE) // 2
    start = np.rint(center - side * [0.5, 0.63]).astype(int)
    start = np.clip(start, 0, np.array(SHAPE) - side)
    return list(map(int, (*start, *(start + side))))


def panels():
    for action, modes in (
        ("smile", ("still", "grin", "opposite", "close")),
        ("aa", ("open",)),
    ):
        pose, cams, identity = load_geometry(
            "contour3", "origin2", "individual", 2, action
        )
        for live in (False, True):
            choices = [k for k in modes if (k == "still") != live]
            if not choices:
                continue
            v = pose.action if live else pose.neutral
            n = directions(v, pose.tri)
            for view in ORDER:
                cam = cams[view]
                if tuple(cam.size) != SHAPE:
                    raise ValueError("Expected the pinned camera")
                for state in choices:
                    gain = -1 if state == "opposite" else 1
                    light = LIGHT[view] * gain
                    box = crop(cam, v, pose) if state == "close" else [0, 0, *SHAPE]
                    if state != "close":
                        pic = render(v, pose.tri, pose.part, n, cam, light, divisor=1)
                        if state == "grin":
                            smile = pic
                    else:
                        pic = smile.crop(box)
                    out = BytesIO()
                    pic.convert("RGB").save(out, format="PNG")
                    yield key(state, view), out.getvalue(), dict(
                        subject=identity,
                        pose=state,
                        light=light,
                        view=view,
                        box=box,
                        size=list(pic.size),
                        source=list(SHAPE),
                    )


def capture(tag, verify=False):
    import hashlib

    folder = BASE / valid(tag)
    start = monotonic()
    if not verify:
        folder.mkdir()
    rows = {}
    for name, png, record in panels():
        path = folder / name / "image.png"
        if verify:
            if path.read_bytes() != png:
                raise ValueError("Not the checked procedural render")
        else:
            exact(path, png)
        rows[name] = dict(record, sha=hashlib.sha256(png).hexdigest())
        print(name, rows[name]["sha"][:10], round(monotonic() - start, 1), flush=True)
    if verify:
        if read(folder / "shots.json") != rows:
            raise ValueError("Different capture")
    else:
        write(folder / "shots.json", rows)
    return rows


def inventory(tag):
    root = BASE / valid(tag)
    rows = read(root / "shots.json")
    if set(rows) != {key(s, k) for s in SETS for k in ORDER}:
        raise ValueError("Missing or unknown shot")
    for name, row in rows.items():
        if (
            key(row["pose"], row["view"]) != name
            or checksum(root / name / "image.png") != row["sha"]
        ):
            raise ValueError("Check synthetic source")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--verify", action="store_true")
    capture(**vars(cli.parse_args()))
