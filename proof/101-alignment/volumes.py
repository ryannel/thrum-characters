"""Paired ablations in one compact plate. Read only new private reports."""

from pathlib import Path
import argparse
from PIL import Image, ImageDraw
from cache100 import valid, ROOT, read
from studio import font


def compare(files, target, frame=100):
    data = [read(d / "ablation.json") for d in files]
    if len({s["level"] for s in data}) != 1:
        raise ValueError("Compare the same subdivision")
    w, h = 1168, 158 + 192 * len(data)
    ink = (31, 42, 52)
    text = (246, 243, 235)
    dim = (188, 202, 210)
    bad = (246, 153, 99)
    light = (88, 199, 192)
    im = Image.new("RGB", (w, h), ink)
    draw = ImageDraw.Draw(im)

    def line(x, y, words, size=17, fg=text, bold=False, anchor="la"):
        draw.text((x, y), words, font=font(size, bold), fill=fg, anchor=anchor)

    line(24, 16, "Where does the volume go in a squat?", 28, bold=True)
    line(
        24,
        61,
        "Same bend, same artist file. Bars show volume lost from rest. The last column counts skin intersections.",
        18,
        dim,
    )
    for x, label in [
        (24, "Subject"),
        (210, "Skinning"),
        (390, "Correctives"),
        (565, "Loss from rest"),
        (1030, "Triangle pairs"),
    ]:
        line(x, 101, label, 17, dim, True)
    for i, rec in enumerate(data):
        y = 138 + i * 192
        line(24, y + 9, rec["subject"], 23, bold=True)
        line(24, y + 46, rec["master"], 18, dim)
        draw.line((24, y - 6, w - 30, y - 6), fill=(59, 73, 83))
        for r, (k, mode, active) in enumerate(
            [
                ("linear", "Linear", "On"),
                ("raw", "Linear", "Off"),
                ("dual", "Dual quaternion", "On"),
                ("bare", "Dual quaternion", "Off"),
            ]
        ):
            series = rec["modes"][k]
            obs = series[str(frame)]
            loss = (1 - obs["litres"] / series["1"]["litres"]) * 100.0
            z = y + 10 + 43 * r
            line(210, z, mode)
            line(390, z, active)
            draw.rectangle((565, z + 4, 880, z + 17), fill=(48, 62, 74))
            if loss >= 0:
                draw.rectangle(
                    (565, z + 4, 565 + min(315, round(35 * loss)), z + 17),
                    fill=bad if loss > 4 else light,
                )
            line(900, z, f"{loss:.2f}%", 18, text, True)
            pairs = obs["pairs"]
            line(1090, z, str(pairs), 18, bad if pairs else text, True, "ra")
    with target.open("xb") as f:
        im.save(f, format="PNG")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out")
    cli.add_argument("studies", nargs="+")
    a = cli.parse_args()
    base = ROOT / ".cache/review101"
    compare([base / valid(k) for k in a.studies], base / (valid(a.out) + ".png"))
