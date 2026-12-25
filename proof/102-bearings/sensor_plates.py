"""Paired repeat views of the calibrated instruments. No new generation."""

import argparse
from time import monotonic
from PIL import Image, ImageDraw
import numpy as np
from correspond import BASE, valid, write, ORDER
from synthetic102 import SETS, key
from meter102 import synthetic, ROOT, manifest, folder, verify, check, TASKS
from plates import label, BG, MUTED, INK
from inspection.projection import unit


def readings(root, sha):
    path = root / "portrait"
    pins = [check(path, t, sha)["data"] for t in TASKS]
    with np.load(path / "normal.npz") as f, np.load(path / "pointmap.npz") as p:
        pairs = [
            (unit(f["normal" + s]), -p["pointmap" + s][..., 2]) for s in ("", "_flip")
        ]
    with Image.open(root / "image.png") as source:
        photos = [source.convert("RGB")]
    valids = [(n[..., 2] > 0.19) & (z < 0.0) for n, z in pairs]
    for (n, z), ok in zip(pairs, valids):
        if not ok.any():
            raise ValueError("No visible field")
        rgb = (127.5 + 127.5 * n).clip(0, 255).astype("B")
        rgb[~ok] = BG
        photos.append(Image.fromarray(rgb))
    # Depth has unknown origin and scale. The displayed contrast is local
    # to this frame pair. No independent stretching of the repeat.
    z0, z1 = np.percentile(
        np.concatenate([z[ok] for (_, z), ok in zip(pairs, valids)]), [3, 99.8]
    )
    if z1 <= z0:
        raise ValueError("No range")
    for (_, z), ok in zip(pairs, valids):
        rgb = np.repeat(
            np.clip(30 + 210 * (z - z0) / (z1 - z0), 0, 255).astype("B")[..., None],
            3,
            2,
        )
        rgb[~ok] = BG
        photos.append(Image.fromarray(rgb))
    err = np.rad2deg(np.arccos(np.clip((pairs[0][0] * pairs[1][0]).sum(-1), -1.0, 1.0)))
    delta = np.clip(
        ((err[..., None] / 30.0).clip(0, 1) * [210.0, 95.0, 40.0]) + [18.0, 35.0, 50.0],
        0,
        255,
    ).astype("B")
    delta[~(valids[0] & valids[1])] = BG
    photos.append(Image.fromarray(delta))
    return photos, dict(sources=[sha, *pins], range=[float(z0), float(z1)])


def pages():
    shots = synthetic()
    for m in SETS:
        yield m, [(k, ROOT / key(m, k), shots[key(m, k)]["sha"]) for k in ORDER]
    plans = manifest()
    for prefix in ("seen", "still", "info"):
        keys = [p.label for p in plans if p.label.startswith(prefix + "_")]
        yield "edit_" + prefix, [
            (k.removeprefix(prefix + "_"), folder(k), verify(k)["sha"]) for k in keys
        ]


def run(tag):
    t = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    allp = {}
    for m, group in pages():
        if m in allp:
            raise ValueError("Repeated plate ID")
        w = 183
        h = 229
        canvas = Image.new("RGB", (w * 6 + 6, (h + 26) * len(group) + 77), BG)
        d = ImageDraw.Draw(canvas)
        label(
            d, (8, 6), m.title() + "    /    normals and relative depth", 21, INK, True
        )
        for j, k in enumerate(
            (
                "Source",
                "Normal",
                "Mirrored",
                "Depth",
                "Mirrored",
                "Δ normal   ·   0–30°",
            )
        ):
            label(d, (w * j + 5, 37), k, 17, MUTED)
        rows = {}
        for i, (k, path, sha) in enumerate(group):
            images, rows[k] = readings(path, sha)
            y = 60 + i * (h + 26)
            label(d, (7, y), k, 16, INK)
            for j, image in enumerate(images):
                canvas.paste(
                    image.resize((w - 3, h - 4), Image.Resampling.LANCZOS),
                    (w * j + 4, y + 22),
                )
        canvas.save(out / (m + ".jpg"), quality=94, subsampling=0)
        allp[m] = rows
        print(m, len(group), flush=True)
    write(out / "plates.json", dict(seconds=round(monotonic() - t, 3), sources=allp))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(**vars(cli.parse_args()))
