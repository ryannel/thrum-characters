"""Heat map of sampled closure failures at fixed aims. Local derived data only."""

import argparse
from PIL import Image, ImageDraw
from studio import font
from target import read
from archive101 import CACHE
from cache100 import valid
from plates import INK, AMBER, MINT, MUTED, BG


def run(tag, labels):
    def load(k):
        x = read(CACHE / valid(k) / "gaze.json")
        z = {
            (v["action"], tuple(v["theta"]), v["fraction"]): i
            for i, v in enumerate(x["rows"])
        }
        if len(z) != len(x["rows"]):
            raise ValueError("Check duplicates")
        return x, z, set(x["failures"])

    samples = [load(k) for k in labels]
    first, a, _ = samples[0]
    if any(v["level"] != first["level"] or y.keys() != a.keys() for v, y, _ in samples):
        raise ValueError("Different sample grids")
    actions = sorted(set(k for k, _, _ in a))
    aims = list(dict.fromkeys(x for _, x, _ in a))
    us = sorted({u for _, _, u in a})
    if (
        len(aims) * len(us) * len(actions) != len(a)
        or len(aims) not in (7, 8)
        or len(samples) > 4
    ):
        raise ValueError("Expected complete matrix")
    w = 21 + 38 * len(aims)
    h = 32
    im = Image.new(
        "RGB", (max(846, w * len(samples) + 142), 179 + h * len(actions)), BG
    )
    dr = ImageDraw.Draw(im)

    def draw(x, y, s, size=16, ink=INK, strong=False):
        dr.text((x, y), s, font=font(size, strong), fill=ink)

    draw(15, 9, "Blink and gaze     /     Failed samples by expression", 22, INK, True)
    draw(
        15,
        46,
        f"Level {first['level']}     ·     {len(us)} closure samples per cell     ·     same eye rotations and poses",
        16,
        MUTED,
    )
    for i, k in enumerate(actions):
        draw(
            17,
            114 + i * h,
            k.upper() if k in ["aa", "oo", "ee"] else k.capitalize(),
            16,
            INK,
            True,
        )
    for j, (row, idx, bad) in enumerate(samples):
        x = 117 + j * w
        draw(
            x,
            79,
            row["master"] + "    " + str(len(bad)) + " / " + str(len(a)),
            18,
            AMBER if bad else MINT,
            True,
        )
        for i, k in enumerate(actions):
            for m, angle in enumerate(aims):
                failed = sum(idx[k, angle, u] in bad for u in us)
                x1 = x + 38 * m
                y1 = 109 + h * i
                dr.rounded_rectangle(
                    (x1, y1, x1 + 34, y1 + 27),
                    3,
                    fill=(
                        (int(100 + 150 * failed / len(us)), 56, 56)
                        if failed
                        else (22, 66, 69)
                    ),
                )
                dr.text(
                    (x1 + 17, y1 + 14),
                    str(failed),
                    font=font(15, True),
                    anchor="mm",
                    fill=INK if failed else MINT,
                )
        for m, (xdir, ydir) in enumerate(aims):
            txt = ("L" if xdir < 0 else "R" if xdir > 0 else "") + (
                "U" if ydir > 0 else "D" if ydir < 0 else ""
            ) or "0"
            dr.text(
                (x + 38 * m + 17, 112 + h * len(actions)),
                txt,
                font=font(13),
                anchor="mt",
                fill=MUTED,
            )
    draw(
        15,
        145 + h * len(actions),
        "Each cell counts contacts, seal leaks or rigid globe errors. L and R follow the camera image.",
        14,
        MUTED,
    )
    with (CACHE / (valid(tag) + ".png")).open("xb") as f:
        im.save(f, "PNG")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("labels", nargs="+")
    run(**vars(cli.parse_args()))
