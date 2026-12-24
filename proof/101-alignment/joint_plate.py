"""Two relights plus worst tangent strain on a bone-aligned material window."""

import argparse
import numpy as np
from PIL import Image, ImageDraw
from target import HOME, SUBJECT
from cache100 import valid
from archive101 import CACHE
from body_motion import sample, signals, orientation, faces
from inspect_master import open_file
from body_guides import transforms
from plates import label, INK, MINT, MUTED, BG
from inspection.dynamics import stretch
from studio import buffer, image


def render(master, joint, level, frame, span, yaws, size):
    body, rig = open_file(HOME / valid(master))
    mod = body.modifiers["Sculpt detail"]
    if not 0 <= level <= mod.total_levels:
        raise ValueError("Check resolution")
    mod.levels = level
    v, t = sample(1)
    p, live = sample(frame)
    j = transforms(rig)
    s = signals(rig, j, orientation(rig))
    if (
        p.shape != v.shape
        or live.shape != t.shape
        or not np.array_equal(faces(t), faces(live))
    ):
        raise ValueError("Lost material order")
    origin = j[joint][0]
    low, high, area = stretch(v, p, t).T
    # Red at a half or below. No thinning of the pose used to compute strain.
    weight = np.clip((0.92 - low) / 0.42, 0.0, 1.0)
    tone = np.array([0.50, 0.65, 0.76])
    tint = (tone + weight[:, None] * (np.array([1.0, 0.07, 0.02]) - tone)).astype("f")
    images = []
    for i, yaw in enumerate(yaws):
        mask = i == 2
        g = buffer(
            p, t if mask else live, origin, span, (size, size), yaw=yaw, pitch=-6
        )
        images.append(
            image(g, -48 if i == 0 else 53, up=24, base=tint[g[0]] if mask else None)
        )
    return s, images


def run(
    label_name,
    masters,
    joint="RightLeg",
    level=2,
    frame=96,
    span=280.0,
    yaws=(93, 151, 151),
    size=384,
    titles=None,
):
    if not 2 <= len(masters) <= 5 or len(yaws) != 3 or yaws[1] != yaws[2]:
        raise ValueError("Check comparison and bearings")
    path = CACHE / (valid(label_name) + ".jpg")
    if path.exists():
        raise FileExistsError(path)
    if titles and len(titles) != len(masters):
        raise ValueError("One title per master")
    clip = Image.new(
        "RGB", ((size + 5) * 3 + 15, 96 + (size + 5) * len(masters) + 36), BG
    )
    b = ImageDraw.Draw(clip)
    label(
        b,
        (14, 14),
        f"{SUBJECT.stem}    /    {joint}    ·    Frame {frame}    ·    Level {level}",
        24,
        INK,
        True,
    )
    names = [
        f"Clay    {yaws[0]:g}°",
        f"Opposite light    {yaws[1]:g}°",
        "Shortest local stretch",
    ]
    for i, name in enumerate(names):
        label(b, (12 + i * (size + 5), 60), name, 19, MUTED)
    signature = None
    for index, key in enumerate(masters):
        s, row = render(key, joint, level, frame, span, yaws, size)
        if signature and s != signature:
            raise ValueError("Different bone transforms")
        signature = s
        for i, im in enumerate(row):
            x, y = 10 + i * (size + 5), 92 + index * (size + 5)
            clip.paste(im, (x, y))
        title = (titles or masters)[index]
        b.rectangle((10, y, 30 + 12 * len(title), y + 32), fill=BG)
        label(b, (18, y + 4), title, 18, MINT, True)
    label(
        b,
        (15, clip.height - 32),
        "Red marks skin compressed to half length or less in one direction. Blue begins at 92%.",
        16,
        MUTED,
    )
    clip.save(path, quality=95)
    print(path, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label_name")
    cli.add_argument("masters", nargs="+")
    cli.add_argument("--joint", default="RightLeg")
    cli.add_argument("--frame", type=int, default=96)
    cli.add_argument("--span", type=float, default=280.0)
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--size", type=int, default=384)
    cli.add_argument("--yaws", nargs=3, type=float, default=(93, 151, 151))
    cli.add_argument("--titles", nargs="+")
    run(**vars(cli.parse_args()))
