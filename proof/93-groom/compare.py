"""Matched controls from exported stills, alongside the original concept."""

from rig import ROOT, CACHE, DEV
from PIL import Image, ImageOps, ImageDraw
import sys


def tile(path, column):
    im = Image.open(path)
    x = column * 340
    return im.crop((x, 30, x + 340, 370))


def compare(names):
    board = Image.new("RGB", (340 * 5, 340 * len(names) + 40), "#222b35")
    row = ImageDraw.Draw(board)
    for i, desc in enumerate(
        [
            "Development reference",
            "First transfer",
            "With roots",
            "Crown, first",
            "Crown, with roots",
        ]
    ):
        row.text((i * 340 + 12, 10), desc, font_size=18, fill="#efdaad")
    for j, n in enumerate(names):
        root = CACHE / n
        concept = ImageOps.fit(
            Image.open(ROOT / "sources" / n / "concept.png"), (340, 340)
        )
        parts = [concept] + [
            tile(d / "groom.jpg", col) for col in [0, 3] for d in [root / "v1", root]
        ]
        for k, im in enumerate(parts):
            board.paste(im, (340 * k, 40 + j * 340))
    board.save(CACHE / ("vs-" + "-".join(names) + ".jpg"), quality=95)


if __name__ == "__main__":
    compare(sys.argv[1:] or DEV)
