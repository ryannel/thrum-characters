"""Reopen the original take and isolate the two deformation contributions in memory."""

import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from target import HOME, SUBJECT
from cache100 import valid, read, ROOT, write, digest
from body_guides import transforms
from inspect_master import evaluated, open_file
from studio import buffer, image, font
from quality import contacts, strains
from inspection.kinetics import center, labels
from inspection.volume import Partition, bands

MODES = (
    ("linear", False, False),
    ("raw", False, True),
    ("dual", True, False),
    ("bare", True, True),
)


def mode(body, dual, mute):
    body.modifiers["Deformation"].use_deform_preserve_volume = dual
    for k in body.data.shape_keys.key_blocks:
        if k.name.startswith("Corrective "):
            k.mute = mute


def measured(v, t, p, cut, ids):
    lo, hi = strains(v, p, t)
    pairs = contacts(p, t)
    vol = cut.measure(p)
    return dict(
        litres=sum(vol.values()),
        parts=vol,
        compression=float(lo.min()),
        stretch=float(hi.max()),
        pairs=len(pairs),
        patches=sorted(set(ids[pairs.ravel()].tolist())),
    )


def report(master, label, level, frames):
    then = monotonic()
    out = ROOT / ".cache/review101" / valid(label)
    out.mkdir(exist_ok=False, parents=True)
    file = HOME / valid(master)
    body, rig = open_file(file)
    name = body.modifiers["Sculpt detail"]
    if not 0 <= level <= name.total_levels:
        raise ValueError(level)
    name.levels = level
    v, t, r = evaluated(1)
    j = transforms(rig)
    t = t[r == 0]
    c = v[t].mean(axis=1)
    ids = labels(c, j)
    cut = Partition.from_mesh(v, t, bands(c, j))
    info = dict(
        subject=SUBJECT.stem,
        master=master,
        sha=digest(file / SUBJECT.blend),
        level=level,
        modes={},
    )
    for key, dual, mute in MODES:
        mode(body, dual, mute)
        stats = {}
        for f in (1, *frames):
            p = evaluated(f, False)
            stats[str(f)] = measured(v, t, p, cut, ids)
            if key == "linear":
                sheet(f, out, p, t, cut, stats["1"], stats[str(f)], j)
        info["modes"][key] = stats
        print(
            key,
            "L, contacts",
            [(f, round(k["litres"], 3), k["pairs"]) for f, k in stats.items()],
            flush=True,
        )
    info["seconds"] = round(monotonic() - then, 2)
    write(out / "ablation.json", info)
    print(label, info["seconds"])


def sheet(frame, out, p, t, cut, rest, current, j):
    w, h = 484, 640
    bg = (24, 32, 39)
    title = (238, 239, 231)
    dim = (178, 194, 204)
    loss = np.array([current["parts"][k] / rest["parts"][k] - 1 for k in cut.names])
    base = np.array([0.56, 0.62, 0.65])
    tint = np.where((loss < 0)[:, None], [1.0, 0.139, 0.038], [0.024, 0.62, 0.85])
    shade = base + (tint - base) * np.clip(abs(loss[:, None]) * 4.5, 0, 1)
    canvas = Image.new("RGB", (2 * w + 482, h + 100), bg)
    brush = ImageDraw.Draw(canvas)
    focus = j["Head"][1, 1] * 0.5
    for i, angle in enumerate([23, 128]):
        buf = buffer(
            p,
            t,
            [0, focus, 20],
            2.20 * focus,
            (w, h),
            yaw=angle,
            pitch=2 if i == 0 else -5,
        )
        colors = shade[cut.tag[buf[0]]]
        shot = image(buf, [-42, 53][i], up=18, base=colors)
        canvas.paste(shot, (i * w, 100))
    brush.text(
        (22, 20),
        f"{SUBJECT.stem}    /    Frame {frame}     ·     Volume enclosed by the skin",
        font=font(29, True),
        fill=title,
    )
    brush.text(
        (23, 62),
        "Blender reload    /    Red indicates loss from rest     ·     Blue indicates gain",
        font=font(20),
        fill=dim,
    )
    x = w * 2 + 32
    brush.text((x, 125), "Whole surface", font=font(25, True), fill=title)
    a = rest["litres"]
    b = current["litres"]
    brush.text((x, 167), f"{a:.2f} L    →    {b:.2f} L", font=font(28), fill=title)
    brush.text(
        (x, 204),
        f"{(b/a-1)*100:+.2f}%     /     {current['pairs']} crossing pairs",
        font=font(20),
        fill=dim,
    )
    keys = [
        ("Pelvis and upper thighs", ["pelvis"]),
        ("Torso and shoulder roots", ["torso"]),
        ("Knee bands", ["left_knee", "right_knee"]),
        ("Lower legs and feet", ["left_calf", "right_calf", "left_foot", "right_foot"]),
        ("Remaining regions", []),
    ]
    visited = set()
    for i, (name, items) in enumerate(keys):
        if not items:
            items = set(cut.names) - visited
        visited.update(items)
        diff = sum(current["parts"][k] - rest["parts"][k] for k in items)
        y = 280 + i * 72
        brush.text((x, y), name, font=font(20), fill=title)
        brush.text(
            (x + 385, y), f"{diff:+.2f} L", anchor="ra", font=font(20, True), fill=title
        )
        brush.rectangle([x, y + 34, x + 385, y + 42], fill=(43, 55, 64))
        brush.rectangle(
            [x, y + 34, x + int(min(abs(diff) / 3, 1) * 385), y + 42],
            fill=(248, 131, 82) if diff < 0 else (85, 202, 222),
        )
    brush.text((x, 668), "Bands share the same moving cuts.", font=font(19), fill=dim)
    brush.text(
        (x, 695), "Colour gives each band's percentage change.", font=font(18), fill=dim
    )
    canvas.save(out / f"bands{frame}.jpg", quality=95, subsampling=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--frames", nargs="+", type=int, default=[43, 100, 145])
    a = cli.parse_args()
    report(a.master, a.label, a.level, a.frames)
