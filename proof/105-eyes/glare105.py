"""Audit missing support around a pupil before using it as a camera marker."""

import argparse
from time import monotonic
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw
from source105 import inputs, OUT, IMG, valid, write, checksum
from inspection.pupil_visibility import evidence
from plates import label, INK, BG, MINT, AMBER, MUTED


def tile(rgb, obs, w, step, name):
    pic = Image.fromarray(rgb)
    a = np.asarray(obs.get("xy", (np.array(pic.size) - 1.0) * 0.5))
    p = w.record
    origin = np.rint(a).astype(int) - np.array([44, 34])
    stamp = pic.crop((*origin, *(origin + [88, 68]))).resize(
        (264, 204), Image.Resampling.BICUBIC
    )
    item = Image.new("RGB", (270, 281), BG)
    item.paste(stamp, (0, 26))
    g = ImageDraw.Draw(item)
    label(g, (2, 3), name, 15, INK, True)

    def mapped(q):
        return (q - origin + 0.5) * 3.0 - 0.5 + [0, 26]

    for points, col in ((w.refused, AMBER), (w.kept, MINT)):
        for x, y in mapped(points):
            g.ellipse((x - 1.6, y - 1.6, x + 1.6, y + 1.6), fill=col)
    if "ellipse" in p:
        q = p["ellipse"]
        angle = np.linspace(0.0, 2.0 * np.pi, 181)
        local = np.c_[np.cos(angle), np.sin(angle)] * q["radii"] @ q["axes"]
        pts = mapped(a + (local + q["center"]) / step)
        for i in range(0, len(pts) - 4, 6):
            g.line([tuple(j) for j in pts[i : i + 4]], fill=INK, width=1)
    if "raw_area" in p:
        v = f"{p['raw_area']:.2f}"
        if "ellipse" in p:
            v += f"    /    {p['ellipse']['area']:.2f}"
        label(g, (2, 234), v + " mm²", 15, MUTED)
    text = p["status"]
    if "arcs" in p:
        text += f"     {p['arcs']} of {p['rays']} rays"
    label(g, (2, 255), text, 15, MINT if p["status"] == "consistent" else AMBER)
    return item


def grid(items, count=5):
    board = Image.new(
        "RGB", (count * 270, ((len(items) + count - 1) // count) * 281), BG
    )
    for i, im in enumerate(items):
        board.paste(im, ((i % count) * 270, (i // count) * 281))
    return board


def run(tag, narrow=False):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    rows = {}
    crop = {}
    for act, k, pl, rgb, obs, sha in inputs(["neutral", "smile", "aa", "ee", "bite"]):
        test = evidence(rgb, pl.step, obs, wide=not narrow)
        key = act + "_" + k
        p = test.record
        rows[key] = dict(result=p, source=sha)
        print(
            key,
            p["status"],
            p.get("arcs"),
            p.get("bins"),
            p.get("gap"),
            np.round(
                [
                    p.get("raw_area", -1.0),
                    p.get("ellipse", {}).get("area", -1.0),
                    p.get("lit", -1.0),
                    p.get("miss", -1.0),
                    p.get("center_change", -1.0),
                ],
                2,
            ),
            flush=True,
        )
        crop[key] = tile(rgb, obs, test, pl.step, key)
    for i in range(0, len(crop), 20):
        grid(list(crop.values())[i : i + 20]).save(
            out / f"arcs{i}.jpg", quality=97, subsampling=0
        )
    grid(
        [
            crop["neutral_" + k]
            for k in ["front_L", "low_L", "right45_R", "left_L", "right_R"]
        ]
    ).save(out / "examples.jpg", quality=97, subsampling=0)
    counts = dict(Counter(r["result"]["status"] for r in rows.values()))
    write(
        out / "audit.json",
        dict(
            narrow=narrow,
            images=rows,
            counts=counts,
            detector=checksum(IMG / "eyesfix1/eye.json"),
            seconds=round(monotonic() - start, 2),
        ),
    )
    print(tag, counts, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--narrow", action="store_true")
    run(**vars(cli.parse_args()))
