"""Plot measured Blender-to-GLB distances with a common spatial and colour scale."""

import argparse
import numpy as np
from PIL import Image, ImageDraw
from target import SUBJECT, HOME, read, digest
from dense import stream, weld, heat
from inspect_master import evaluated, open_file
from studio import save, font


def render(label, frames):
    path = HOME / label
    runtime = read(path / "runtime.json")
    info, tri, cloud = stream(path, [1, *frames])
    body, rig = open_file(path)
    body.modifiers["Sculpt detail"].levels = runtime["level"]
    base, t, r = evaluated(1)
    groups, mapping, unique, inv, tags = weld(label, base, t, r, info, tri, cloud[0])
    _, once = np.unique(mapping, return_index=True)
    imgs = []
    for frame, positions in zip(frames, cloud[1:]):
        p = evaluated(frame, False)
        errors = np.linalg.norm(p[mapping] - positions, axis=1)
        img = heat(positions[once], inv[tri], errors[once], frame)
        imgs.append((img, np.percentile(errors[groups == 0], [99, 100])))
    return imgs


def compare(before, after, output):
    if digest(HOME / before / SUBJECT.blend) != digest(HOME / after / SUBJECT.blend):
        raise ValueError("Compare exports from one master")
    a, b = [render(name, [43, 97]) for name in (before, after)]
    w, h = a[0][0].size
    gap, top, bottom = 11, 128, 98
    out = Image.new("RGB", (4 * (w + gap) + gap + 12, h + top + bottom), (19, 30, 39))
    draw = ImageDraw.Draw(out)
    draw.text(
        (24, 16),
        SUBJECT.title+"            •            Blender to glTF      /      distance from the master",
        fill=(247, 247, 241),
        font=font(36, True),
    )
    draw.text(
        (25, 69),
        "Same poses and camera. Each colour represents the 3D error at the exported skin vertices.",
        fill=(199, 211, 219),
        font=font(26),
    )
    for k, (shot, (p99, peak)) in enumerate([a[0], b[0], a[1], b[1]]):
        x = gap + k * (w + gap) + (12 if k > 1 else 0)
        out.paste(shot, (x, top))
        draw.text(
            (x + 15, top + 14),
            ("REACH" if k < 2 else "BEND")
            + "    /    "
            + ("Updated" if k % 2 else "Previous"),
            fill=(241, 245, 243),
            font=font(24, True),
        )
        draw.text(
            (x + 15, top + h + 22),
            f"99th percentile   {p99:.2f} mm       Peak   {peak:.2f} mm",
            fill=(223, 230, 232),
            font=font(23),
        )
    for i, (rgb, caption) in enumerate(
        [
            ("#6e83a5", "under 0.1"),
            ("#44c6c7", "0.25"),
            ("#f6b756", "1"),
            ("#fa6947", "4+ mm"),
        ]
    ):
        x = out.width - 748 + 173 * i
        draw.ellipse((x, 73, x + 22, 95), fill=rgb)
        draw.text((x + 34, 69), caption, fill=(229, 231, 237), font=font(23))
    save(out, HOME / "review" / (output + ".jpg"), 2000)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("before")
    cli.add_argument("after")
    cli.add_argument("--label", default="transfer-rig")
    opts = cli.parse_args()
    compare(opts.before, opts.after, opts.label)
