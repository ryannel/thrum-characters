"""Visualise a contact on one common sagittal section through the actual meshes."""

from time import monotonic
import argparse
import numpy as np
from PIL import Image, ImageDraw
from data107 import valid, write, digest, OUT
from bind107 import Stage
from trace107 import masks, tally, forbidden
from inspection.contacts import Contacts
from inspection.mesh_cut import section, interior
from harness.lingual_volume import volume, closed
from plates import label, BG, MUTED, INK, MINT

SKIN = (232, 168, 123)
BLADE = (110, 207, 218)
RED = (248, 97, 96)
FILL = {5: (90, 102, 108), 6: (90, 102, 108), 7: (33, 100, 112)}
EDGE = {1: SKIN, 5: INK, 6: INK, 7: BLADE, 8: (134, 102, 90), 9: (134, 102, 90)}
FRAME = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])


def tile(p, t, group, c, w, h, scale):
    aa = 2
    idx, lines, _ = section(p, t, c, FRAME)
    lines = (lines * scale + np.array([0.5 * w, 0.5 * h])) * aa
    use = group[idx]
    back = np.full((h * aa, w * aa, 3), [24, 34, 43], dtype="B")
    occ = {}
    for k, color in FILL.items():
        occ[k] = z = interior(lines[use == k], w * aa, h * aa)
        back[z] = color
    overlap = (occ[5] | occ[6]) & occ[7]
    back[overlap] = RED
    im = Image.fromarray(back)
    d = ImageDraw.Draw(im)
    for k in [8, 9, 1, 7, 5, 6]:
        for seg in lines[use == k]:
            d.line(seg.ravel().tolist(), EDGE[k], width=aa * (1 if k >= 8 else 2))
    if overlap.any():
        iy, ix = np.where(overlap)
        x, y = np.mean(ix), np.mean(iy)
        r = max(10 * aa, 5 * aa + (np.ptp(ix) + np.ptp(iy)) * 0.35)
        d.ellipse((x - r, y - r, x + r, y + r), outline=RED, width=2 * aa)
    return im.resize((w, h), Image.Resampling.LANCZOS), float(
        overlap.sum() / (scale * aa) ** 2
    )


def run(
    tag, src="blade1", before="extend2", travel="travel6", x=-0.5, control="tongueOut"
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    a = Stage(before, travel)
    b = Stage(src, travel)
    m = a.m
    t = m["tri"]
    part = masks(m)
    center = m["anchor"] + [x, -14.0, 6.0]
    w, h, scale = 296, 232, 6.45
    z = m["tongue"]
    T = t[part == 7] - z[0]
    closed(T, len(z))
    cases = [
        (i, n) for i, n in enumerate(a.names) if n.startswith("path/" + control + "/")
    ]
    indices = [(0, "rest")] + cases + [(a.names.index("control/" + control), "full")]
    outrows = {}
    left, top = 118, 96
    pick = [0.15, 0.25, 0.325, 0.425, 0.65, 1.0]

    def heads():
        im = Image.new("RGB", (left + len(pick) * (w + 5), top + 2 * (h + 6) + 52), BG)
        d = ImageDraw.Draw(im)
        label(
            d,
            (16, 10),
            "Tongue travel     /     Section through the incisors",
            19,
            INK,
            True,
        )
        label(
            d, (16, 42), f"{abs(x):g} mm from midline     ·     5 mm scale", 16, MUTED
        )
        d.line((338, 51, 338 + scale * 5, 51), MUTED, width=3)
        for k, txt, c in [
            (473, "Enamel", INK),
            (586, "Tongue", BLADE),
            (694, "Lip lining", SKIN),
            (840, "Overlap on slice", RED),
        ]:
            label(d, (k, 28), txt, 17, c, True)
        for i, k in enumerate(["Unassisted", "Blade lift"]):
            label(d, (10, top + (h + 6) * i + h / 2 - 9), k, 16, INK, True)
        label(
            d,
            (15, top + 2 * (h + 6) + 7),
            "Extension (%)     ·     Red counts show all intersecting triangle pairs in 3D, including those outside the slice.",
            16,
            MUTED,
        )
        return im, d

    im, d = heads()
    with Contacts(m["rest"], t) as tree:
        for i, n in indices:
            v = a.rec["states"][a.names[i]]["controls"].get(control, 0.0)
            outrows[n] = {}
            for hidx, stage in enumerate([a, b]):
                p = stage.position(i)
                hits = forbidden(tree.pairs(p), part)
                stats = tally(hits, part) if len(hits) else {}
                chosen = np.flatnonzero(abs(np.array(pick) - v) < 0.001)
                record = dict(
                    u=v,
                    hits=stats,
                    volume=volume(p[z], T),
                    tip=(p[z][p[z, 2].argmax()] - m["anchor"]).tolist(),
                )
                if len(chosen):
                    pic, area = tile(p, t, part, center, w, h, scale)
                    record["overlap_mm2"] = area
                    j = int(chosen[0])
                    X = left + j * (w + 5)
                    Y = top + hidx * (h + 6)
                    im.paste(pic, (X, Y))
                    if not hidx:
                        label(d, (X + 6, top - 27), f"{v*100:g}%", 17, INK, True)
                    label(
                        d,
                        (X + 7, Y + 5),
                        str(len(hits)) + " pairs" if len(hits) else "Clear",
                        15,
                        RED if len(hits) else MINT,
                        True,
                    )
                outrows[n][stage.src] = record
    im.save(out / "section.png")
    # Compact comparison keeps both contact examples and one free reach.
    jx = [0, 2, 4]
    short = Image.new("RGB", (left + len(jx) * (w + 5), im.height), BG)
    short.paste(im.crop((0, 0, short.width, top - 28)), (0, 0))
    short.paste(im.crop((0, top - 28, left, im.height)), (0, top - 28))
    for j, k in enumerate(jx):
        v = left + k * (w + 5)
        short.paste(
            im.crop((v, top - 28, v + w + 5, im.height - 52)),
            (left + j * (w + 5), top - 28),
        )
    short.paste(
        im.crop((0, im.height - 52, short.width, im.height)), (0, im.height - 52)
    )
    short.save(out / "section_short.png")
    write(
        out / "section.json",
        dict(
            travel=travel,
            src=src,
            before=before,
            control=control,
            x=x,
            rows=outrows,
            inputs=[digest(OUT / k / "bind.json") for k in [before, src]],
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(
        tag,
        [(k, sum(bool(r[k]["hits"]) for r in outrows.values())) for k in [before, src]],
        round(monotonic() - tick, 2),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--src", default="blade1")
    cli.add_argument("--before", default="extend2")
    cli.add_argument("--travel", default="travel6")
    cli.add_argument("--x", type=float, default=-0.5)
    run(**vars(cli.parse_args()))
