"""Stress compounded gaze, smile and speech on the reopened master. No external calls."""

from time import monotonic
import argparse
import numpy as np
from PIL import Image, ImageDraw
from screen100 import reel, FPS
from studio import font
from target import read, write, digest, HOME, SUBJECT
from cache100 import valid
from archive101 import CACHE
from perform import setup, change, openings
from inspect_master import evaluated, render
from articulation100 import blend
from interior import components
from inspection.dynamics import Motion
from inspection.regions import head_regions
from gaze_matrix import aim, pivots, residual, centers

STOPS = (
    ("rest", 1),
    ("smile", 17),
    ("smile+shut", 5),
    ("smile", 6),
    ("smile+look", 11),
    ("smile", 10),
    ("aa", 15),
    ("oo", 10),
    ("aa+shut", 8),
    ("aa", 5),
    ("sad", 14),
    ("sad+shut", 5),
    ("sad", 6),
    ("rest", 17),
)


def controls(k, recipes):
    label, *options = k.split("+")
    values = {} if label == "rest" else recipes[label]["controls"].copy()
    if "shut" in options:
        values.update(eyeBlinkLeft=1.0, eyeBlinkRight=1.0)
    if "look" in options:
        values.update(
            eyeLookInLeft=0.72,
            eyeLookOutRight=0.72,
            eyeLookDownLeft=0.28,
            eyeLookDownRight=0.28,
        )
    return values


def sequence(rec):
    a = {}
    for k, n in STOPS:
        b = controls(k, rec)
        for i in range(1, n + 1):
            t = 0.5 - 0.5 * np.cos(i * np.pi / n)
            yield k, i == n, blend(a, b, t)
        a = b


def run(master, label, level=1, size=480, movie=True, stationary=False):
    tick = monotonic()
    out = CACHE / valid(label)
    src = HOME / valid(master)
    rec = read(src / "recipes.json")
    keys, rig, rest, t, r = setup(src, level)
    balls = pivots(rest, t, r)
    origins = centers(rig)
    _, whole, parts = evaluated(1)
    eyes = rest[np.unique(t[r == 3])]
    center = eyes.mean(0)
    joints = np.stack(
        [eyes[eyes[:, 0] < center[0]].mean(0), eyes[eyes[:, 0] >= center[0]].mean(0)]
    )
    raw = np.load(HOME / rec["options"]["src"] / "basis.npz")
    lips = raw["limit"][[474, 493]].mean(0) - [0.0, float(raw["ground"]), 0.0]
    positions = rest[t[r == 0]].mean(1)
    reg = head_regions(positions, np.ones(len(positions), bool), lips, joints)
    names = np.array(["other", *reg.names])[reg.ids]
    motion = Motion(rest, t[r == 0], names, FPS)
    keep = rest[whole, 1].max(1) > lips[1] - 106.0
    head = whole[keep]
    ids = parts[keep]
    out.mkdir(exist_ok=False)
    # The review MP4 uses 4:2:0 and needs an even raster in both directions.
    dims = (size + size % 2, 2 * round(size * 0.58))
    frames = []
    stills = []
    total = sum(n for k, n in STOPS)
    proc = reel(out / "orbit.mp4", dims) if movie else None
    try:
        for i, (tag, stop, state) in enumerate(sequence(rec["actions"])):
            if not set(state).issubset(keys.keys()):
                raise ValueError("Unknown control")
            rotations = aim(rig, {} if stationary else state)
            p = change(keys, state)
            rigid = residual(
                balls, rest.astype(float), p.astype(float), rotations, origins
            )
            if rigid > 0.002:
                raise ValueError("Gaze did not follow eye bones")
            hits, _ = components(p, t, r)
            zones = motion.add(i, p)
            phase = i / (total - 1.0)
            yaw = 56.0 * np.sin(2 * np.pi * phase + 0.3)
            pitch = 14.0 * np.cos(4 * np.pi * phase)
            light = 59.0 * np.cos(4 * np.pi * phase + 0.34)
            patch = openings(p, t, r, rest) if stop else None
            if hits or stop:
                print(i, tag, hits, patch and patch[:4], flush=True)
            frames.append(
                dict(
                    id=i,
                    tag=tag,
                    stop=stop,
                    pose=state,
                    angle=[float(yaw), float(pitch), float(light)],
                    contacts=hits,
                    globe_error_mm=rigid,
                    areas=patch,
                    zones=zones,
                )
            )
            if proc:
                im = render(
                    p,
                    head,
                    ids,
                    focus=center + [0.0, -23.0, -58.0],
                    span=243.0,
                    size=dims,
                    yaw=yaw,
                    pitch=pitch,
                    light=light,
                    up=27.0,
                )
                draw = ImageDraw.Draw(im)
                draw.text(
                    (10, dims[1] - 28),
                    f"{i:03d}   {tag}",
                    font=font(16, True),
                    fill=(255, 149, 118) if hits else (231, 240, 235),
                )
                proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
                if stop:
                    stills.append(im.resize((205, 238)))
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise ValueError("Encoding")
    if stills:
        sheet = Image.new("RGB", (205 * 7, 238 * 2), (24, 30, 35))
        for i, im in enumerate(stills):
            sheet.paste(im, (205 * (i % 7), 238 * (i // 7)))
        sheet.save(out / "actions.jpg", quality=95)
    stats = dict(
        label=master,
        independent_eye_bones=not stationary,
        sha=digest(src / SUBJECT.blend),
        recipe=digest(src / "recipes.json"),
        time=round(monotonic() - tick, 2),
        level=level,
        fps=FPS,
        frames=frames,
        collisions=sum(bool(x["contacts"]) for x in frames),
    )
    write(out / "passage.json", stats)
    print(master, stats["time"], len(frames), stats["collisions"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--size", type=int, default=480)
    cli.add_argument("--no-movie", action="store_false", dest="movie")
    cli.add_argument(
        "--stationary",
        action="store_true",
        help="Reproduce the early lid-only control test",
    )
    run(**vars(cli.parse_args()))
