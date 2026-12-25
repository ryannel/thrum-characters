"""A comparison from two reports with identical plates, recipes and cameras."""

import argparse
from PIL import Image, ImageDraw
from plates import label, BG, MUTED, INK
from mouth103 import OUT, CACHE, read, valid, write, checksum


def run(tag, before, after, actions, width=305):
    out = OUT / valid(tag)
    out.mkdir()
    roots = [CACHE / valid(k) for k in (before, after)]
    books = [read(r / "report.json") for r in roots]
    stamp = {}
    h = round(298 * width / 520)
    stride = h + 33
    b = Image.new("RGB", (width * 3 + 26, 51 + len(actions) * stride), BG)
    g = ImageDraw.Draw(b)
    for i, k in enumerate(["Reference", "Before", "Trial"]):
        label(g, (10 + (width + 4) * i, 11), k, 20, INK, True)
    for j, k in enumerate(actions):
        rows = [book["cases"][k] for book in books]
        if rows[0] != rows[1]:
            raise ValueError("Check camera, plate and recipe")
        stem = valid(k.replace("/", "_"))
        if rows[0]["plate"] != stem + ".jpg":
            raise ValueError("Check plate name")
        paths = [root / (stem + ".jpg") for root in roots]
        stamp[k] = [checksum(p) for p in paths]
        y = 43 + stride * j
        label(g, (10, y + 2), k.replace("/", "    /    ").capitalize(), 15, MUTED)
        for i, p in enumerate([paths[0], *paths]):
            with Image.open(p) as im:
                if im.width != 1132 or im.height < 1015:
                    raise ValueError("Changed report layout")
                x = 4 + (564 if i else 0) + 20
                cell = im.crop((x, 119, x + 520, 417)).resize(
                    (width, h), Image.Resampling.LANCZOS
                )
                b.paste(cell, (10 + (width + 4) * i, y + 24))
    b.save(out / "mouth.jpg", quality=97, subsampling=0)
    write(
        out / "inputs.json",
        dict(reports=[checksum(r / "report.json") for r in roots], images=stamp),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("before")
    cli.add_argument("after")
    cli.add_argument("actions", nargs="+")
    cli.add_argument("--width", type=int, default=305)
    run(**vars(cli.parse_args()))
