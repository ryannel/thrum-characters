"""Show a gesture and its movement fields at matching scale across two signed reports."""

import argparse
from history import CACHE, open_run
from inspection.records import token, compare
from PIL import Image, ImageDraw
from studio import font
from plates import INK, AMBER, MINT, MUTED, BG


def run(before, after, output, case, *, width=300, labels=None):
    a, _ = open_run(before)
    b, _ = open_run(after)
    compare(a, b)
    if a["kind"] != "face" or case not in a["cases"]:
        raise ValueError("Check common case")

    def tile(f, r, j, i):
        img = Image.open(CACHE / f / token(r["cases"][case]["plate"]))
        if img.size != (1382, 936):
            raise ValueError("Check plate format")
        x = 16 + i * 339
        y = 82 + j * 391
        return img.crop((x, y, x + 332, y + 382)).resize(
            (width, h), Image.Resampling.LANCZOS
        )

    h = round(1.15 * width)
    canvas = Image.new("RGB", (3 * (width + 6) + 18, h * 2 + 118), BG)
    d = ImageDraw.Draw(canvas)

    def text(x, y, msg, color=INK, size=18, bold=False):
        d.text((x, y), msg, font=font(size, bold), fill=color)

    text(
        12,
        10,
        a["actor"].capitalize() + "    /    " + case.replace("/", "    ·    "),
        INK,
        21,
        True,
    )
    fields = labels or ["Reference", a["stage"], b["stage"]]
    for i, (f, r, j) in enumerate([(before, a, 0), (before, a, 1), (after, b, 1)]):
        x = 12 + i * (width + 6)
        text(x, 45, fields[i], MINT if not i else INK, 18, True)
        canvas.paste(tile(f, r, j, 1), (x, 73))
        canvas.paste(tile(f, r, j, 3), (x, 77 + h))
    y = 2 * h + 86
    text(12, y, "Depth change from rest", MUTED, 16, True)
    text(width + 18, y, "Blue   ·   receding", (130, 203, 255), 16)
    text(width * 2 + 24, y, "Gold   ·   approaching", AMBER, 16)
    with (CACHE / (token(output) + ".jpg")).open("xb") as h:
        canvas.save(h, "JPEG", quality=95, subsampling=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output", "case"):
        cli.add_argument(name)
    cli.add_argument("--width", type=int, default=300)
    cli.add_argument("--labels", nargs=3)
    run(**vars(cli.parse_args()))
