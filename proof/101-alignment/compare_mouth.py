"""Generate a concise registered crop comparison from two signed mouth reports."""

import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from history import CACHE, open_run
from inspection.records import token, compare
from studio import font


def pair(before, after, case, key, w=380, channel="tongue", labels=None):
    a, _ = open_run(before)
    b, _ = open_run(after)
    compare(a, b)
    if a["kind"] != "mouth" or len(case) > 6:
        raise ValueError("Check mouth comparison")
    height = round(w * 2 / 3)
    pitch = 2 * height + 63
    size = (w * 3 + 12, 55 + pitch * len(case))
    bg = (24, 33, 45)
    ink = (240, 242, 235)
    dim = (184, 199, 210)
    im = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(im)
    for i, desc in enumerate(labels or ["Photo and estimate", a["stage"], b["stage"]]):
        d.text((12 + (w + 4) * i, 14), desc, fill=ink, font=font(21, True))
    for j, k in enumerate(case):

        def read(root, r, x):
            source = CACHE / root / token(r["cases"][k]["plate"])
            img = Image.open(source)
            if img.size not in ((1132, 1015), (1132, 1528)):
                raise ValueError(f"Check sheet geometry {img.size}")
            return [
                img.crop((x, y, x + 560, y + 373)).resize(
                    (w, height), Image.Resampling.LANCZOS
                )
                for y in (80, 488)
            ]

        y = 55 + pitch * j
        for i, col in enumerate(
            (read(before, a, 4), read(before, a, 568), read(after, b, 568))
        ):
            for l, patch in enumerate(col):
                im.paste(patch, (3 + i * (w + 4), y + l * (height + 3)))
        name = k + "/" + token(channel) + "/overlap"
        m = a["rows"][name]["details"]
        n = b["rows"][name]["details"]
        for i, num in enumerate([m["observed"], m["mesh"], n["mesh"]]):
            x = 12 + (w + 4) * i
            wording = k.replace("/", "  ·  ") + "    " if not i else ""
            d.text(
                (x, y + height * 2 + 10),
                wording + f"{channel.replace('_',' ')}   {num:.1f} mm²",
                fill=dim,
                font=font(17, True),
            )
    with (CACHE / (token(key) + ".jpg")).open("xb") as h:
        im.save(h, "JPEG", quality=95, subsampling=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("before")
    cli.add_argument("after")
    cli.add_argument("key")
    cli.add_argument("case", nargs="+")
    cli.add_argument("--channel", default="tongue")
    cli.add_argument("--labels", nargs=3)
    cli.add_argument("--w", type=int, default=380)
    pair(**vars(cli.parse_args()))
