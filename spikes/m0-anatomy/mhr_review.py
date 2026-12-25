"""Magnified clay witnesses. Add --reloaded after building the Blender trials."""

import argparse

from PIL import Image

import clay
from mhr import build
from mhr_assets import OUT
from playback import Playback
from study import CLOCK
from trial import ACTORS, controls, neutral

POSES = (
    [(0, 0), (1, 0), (1, 1), (2, 0), (3, 1), (4, 0.5), (5, 0)],
    [(1, 0), (1, 0.5), (1, 1), (2, 0), (2, 0.5), (2, 1), (3, 0.5), (3, 1), (5, 0), (5, 0.50)],
    [(4, 0), (4, 0.33), (4, 0.50), (4, 0.74), (4, 1)],
)


def review(actor, lod, poses=None, zoom=0, ss=1, reloaded=False):
    m = build(actor, lod)
    stream = Playback(f"mhr{lod}", actor) if reloaded else None
    if poses is None:
        poses = POSES[zoom]
    w, h, span, ctr = [
        (384, 448, 232, None),
        (346, 244, 82, m.wet - [0, 0, 6]),
        (360, 216, 62, m.eyes["EyeLeft"]),
    ][zoom]
    cameras = (
        [(0, 0), (45, 0), (90, 0), (-15, -27)] if zoom != 2 else [(0, 0), (30, 0), (65, 0), (-15, -24)]
    )
    plate = Image.new("RGB", (w * len(cameras), len(poses) * h))
    for j, (k, time) in enumerate(poses):
        if stream is None:
            c = controls(actor, k, time) if k else neutral()
            data = clay.scene(m, c)
        else:
            start, end = CLOCK[k - 1] if k else (0, 0)
            data = stream.scene(round(start + (end - start) * time), rays=20)
        for i, (az, el) in enumerate(cameras):
            img = clay.render(data, az, el, w=w, h=h, span=span, center=ctr, ss=ss)
            plate.paste(img, (i * w, h * j))
    OUT.mkdir(exist_ok=True, parents=True)
    file = OUT / f"{actor}-{lod}-{zoom}{'-blender' if reloaded else ''}.png"
    plate.save(file)
    print(file, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", choices=ACTORS)
    parser.add_argument("--lod", type=int, choices=(0, 1))
    parser.add_argument("--zoom", type=int, choices=(0, 1, 2), help="0 head, 1 mouth, 2 left eye")
    parser.add_argument("--reloaded", action="store_true")
    args = parser.parse_args()
    for actor in [args.actor] if args.actor else ACTORS:
        for lod in [args.lod] if args.lod is not None else (0, 1):
            for zoom in [args.zoom] if args.zoom is not None else range(3):
                review(actor, lod, zoom=zoom, ss=2 if zoom else 1, reloaded=args.reloaded)
