"""Show the reference, unchanged reloaded person, cut swap and authoring delta."""

from rig import ROOT, CACHE
from PIL import Image, ImageOps, ImageDraw, ImageChops
import sys


def cell(n, mode, view):
    sheet = Image.open(CACHE / n / (mode + ".jpg"))
    if sheet.size != (1700, 740):
        raise ValueError(f"{n} {mode} sheet size")
    x = 340 * (view % 5)
    y = 30 + 370 * (view // 5)
    return sheet.crop((x, y, x + 340, y + 340))


def table(names):
    result = Image.new("RGB", (5 * 340, 42 + len(names) * 340), "#202830")
    draw = ImageDraw.Draw(result)
    for k, title in enumerate(
        [
            "Portrait input",
            "Fitted and reloaded",
            "Style swap",
            "Crown before comb",
            "Crown after comb",
        ]
    ):
        draw.text((k * 340 + 12, 9), title, fill="#f3d9b4", font_size=18)
    for row, n in enumerate(names):
        ref = ImageOps.fit(
            Image.open(ROOT / ".cache/take84" / n / "front.png").convert("RGB"),
            (340, 340),
        )
        items = [
            ref,
            cell(n, "groom", 0),
            cell(n, "swap", 0),
            cell(n, "groom", 3),
            cell(n, "edited", 3),
        ]
        if not ImageChops.difference(items[-1], items[-2]).getbbox():
            raise ValueError(f"{n} edit missing")
        for i, im in enumerate(items):
            result.paste(im, (340 * i, 42 + 340 * row))
        draw.rectangle((0, 42 + 340 * row, 88, 69 + 340 * row), fill="#202830")
        draw.text((7, 45 + 340 * row), n.title(), fill="#fff7eb", font_size=16)
    result.save(CACHE / ("changes-" + "-".join(names) + ".jpg"), quality=96)


if __name__ == "__main__":
    table(sys.argv[1:])
