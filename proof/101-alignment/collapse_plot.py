"""Plot worst directional length through a known suspect range, on the same patch."""

import argparse
from PIL import Image, ImageDraw
from plates import label, INK, BG, MUTED, AMBER, MINT
from archive101 import CACHE
from target import read
from cache100 import valid


def run(label_name, logs, titles=None):
    info = [read(CACHE / valid(key) / "compression.json") for key in logs]
    titles = titles or [d["master"] for d in info]
    if len(logs) != len(titles) or len(titles) > 4:
        raise ValueError("Check labels")
    d = info[0]

    def spec(row):
        return (
            row["locator"],
            row["zone"],
            row["faces"],
            {
                level: [(t["frame"], t["action"], t["weights"]) for t in items]
                for level, items in row["series"].items()
            },
        )

    if any(spec(row) != spec(d) for row in info):
        raise ValueError("Different patch or motion")
    ids = sorted(d["series"], key=int)
    frames = d["series"][ids[0]]
    width = 190 + 256 * len(logs)
    sheet = Image.new("RGB", (width, 180 + 50 * len(ids)), BG)
    g = ImageDraw.Draw(sheet)
    label(
        g,
        (20, 13),
        "Compression    /    "
        + d["zone"].replace(".R", "  ·  right").replace(".L", "  ·  left"),
        26,
        INK,
        True,
    )
    label(
        g,
        (20, 53),
        f"Shortest local length as a percentage of rest    ·    frames {frames[0]['frame']} to {frames[-1]['frame']}",
        18,
        MUTED,
    )
    label(g, (20, 100), "Subdivision", 18, MUTED, True)
    for i, title in enumerate(titles):
        label(g, (182 + 256 * i, 100), title, 18, INK, True)
    for j, key in enumerate(ids):
        y = 131 + j * 50
        g.line((20, y, width - 20, y), fill=(46, 62, 72), width=1)
        label(g, (20, y + 10), "L" + key, 18, MUTED)
        for i, row in enumerate(info):
            x = 182 + 256 * i
            low = min(
                min(r[m]["min_ratio"] for m in ["fixed", "live"])
                for r in row["series"][key]
            )
            c = MINT if i == len(logs) - 1 else AMBER
            label(g, (x, y + 10), f"{100*low:.2f}%", 19, c, True)
            g.rounded_rectangle((x + 87, y + 19, x + 230, y + 26), 3, fill=(44, 61, 73))
            g.rectangle(
                (x + 87, y + 19, x + 87 + max(1, round(min(1.0, low) * 143)), y + 26),
                fill=c,
            )
    label(
        g,
        (20, sheet.height - 38),
        "Minimum over both triangle layouts. A full bar is resting length.",
        16,
        MUTED,
    )
    with (CACHE / (valid(label_name) + ".png")).open("xb") as f:
        sheet.save(f, format="PNG")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label_name")
    cli.add_argument("logs", nargs="+")
    cli.add_argument("--titles", nargs="+")
    run(**vars(cli.parse_args()))
