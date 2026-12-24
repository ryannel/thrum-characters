"""Contact sheet of verified native renders. No reconstruction or enhancement."""

from PIL import Image, ImageOps, ImageFont, ImageDraw
from cache100 import proof, valid, REVIEW, exact
from io import BytesIO
from pathlib import Path
import argparse

PAPER = (232, 230, 224)
INK = (28, 38, 44)


def face(size=21, bold=False):
    for base in (
        "/System/Library/Fonts/Supplemental/Arial",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans",
    ):
        f = Path(base + (" Bold" if bold else "") + ".ttf")
        if f.is_file():
            return ImageFont.truetype(str(f), size)
    return ImageFont.load_default(size=size)


def board(rows, labels=None, title="", height=710):
    h = height
    caption = 44 if labels else 0
    top = 66 if title else 9
    widths = [
        max(round(im.width * h / im.height) for im in col)
        for col in zip(*rows, strict=True)
    ]
    H = len(rows) * (h + 8 + caption) + top
    W = sum(widths) + 8 * (len(widths) + 1)
    sheet = Image.new("RGB", (W, H), INK)
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((18, 18), title, font=face(26, True), fill=PAPER)
    for i, seq in enumerate(rows):
        x = 8
        y = top + (caption + h + 8) * i
        for j, (im, w) in enumerate(zip(seq, widths)):
            sub = ImageOps.contain(im, (w, h), method=Image.Resampling.LANCZOS)
            sheet.paste(sub, (x + (w - sub.width) // 2, y + (h - sub.height) // 2))
            if labels:
                draw.text(
                    (x + 10, y + h + 10), str(labels[i][j]), font=face(20), fill=PAPER
                )
            x += w + 8
    return sheet


def save(image, tag):
    b = BytesIO()
    image.save(b, "JPEG", quality=95, subsampling=0)
    return exact(REVIEW / (valid(tag) + ".jpg"), b.getvalue())


def make(keys, tag, head, captions=None, height=770, cols=0, box=None):
    cols = cols or len(keys)
    pool = [proof(k) for k in keys]
    if box:
        pool = [
            i.crop(tuple(round(a * z) for a, z in zip(list(i.size) * 2, box)))
            for i in pool
        ]

    def group(a):
        return [a[i : i + cols] for i in range(0, len(a), cols)]

    return save(board(group(pool), group(captions or keys), head, height), tag)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("names", nargs="+")
    cli.add_argument("--header", default="")
    cli.add_argument("--height", type=int, default=760)
    cli.add_argument("--cols", type=int, default=0)
    cli.add_argument("--box", nargs=4, type=float)
    a = cli.parse_args()
    print(make(a.names, a.tag, a.header, height=a.height, cols=a.cols, box=a.box))
