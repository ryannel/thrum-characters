"""Anatomical sections of the same weighed pose samples used in collision tests."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from studio import save, board
from target import HOME
from cache100 import valid
from occlusion100 import cached
import argparse


def sections(v, t, r, x):
    u = v[t]
    inside = u[:, :, 0] < x
    i, j = np.where(inside != np.roll(inside, -1, 1))
    a = u[i, j]
    b = u[i, (j + 1) % 3]
    p = a + (b - a) * ((x - a[:, 0]) / (b[:, 0] - a[:, 0]))[:, None]
    return p.reshape(-1, 2, 3), r[i[::2]]


def plate(d, pos, name, x=3.0, scale=6.4):
    p = pos[list(d["names"]).index(name)]
    st, tag = sections(p - d["lip"], d["t"], d["r"], x)
    hz = 3
    w = round(84 * scale)
    h = round(68 * scale)
    im = Image.new("RGB", (hz * w, hz * h), (27, 37, 44))
    dr = ImageDraw.Draw(im)
    for i in range(-60, 20, 10):
        su = (64 + i) * scale * hz
        dr.line((su, 0, su, hz * h), (38, 49, 59), hz)
    for j in range(-40, 30, 10):
        sv = (26 - j) * scale * hz
        dr.line((0, sv, hz * w, sv), (38, 49, 59), hz)
    xy = (st[:, :, [2, 1]] * [1, -1] + [64, 26]) * scale * hz
    for at, c in [(6, "#AA8394"), (5, "#E1916F"), (4, "#FEF1CC"), (0, "#77DDD3")]:
        for seg in xy[tag == at]:
            dr.line(seg.ravel().tolist(), c, round(hz * 1.95))
    return im.resize((w, h), Image.Resampling.LANCZOS)


def chart(d, samples, states, target, x=3.0):
    rows = [[plate(d, pos, name, x) for name in states] for pos in samples]
    save(
        board(
            rows,
            [k.removeprefix("pose_").title() for k in states],
            "Cross section   /   10 mm grid     ·     Skin, crowns, gums and tongue",
        ),
        target,
        2250,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--sources", nargs="+", required=True)
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--offset", type=float, default=3.0)
    cli.add_argument("--states", nargs="+", default=["rest", "pose_smile", "pose_aa"])
    a = cli.parse_args()
    src = [cached(k, a.level) for k in a.sources]
    names = [list(d["names"]) for d in src]
    if any(
        not np.array_equal(d["t"], src[0]["t"]) or list(d["names"]) != names[0]
        for d in src
    ):
        raise ValueError("Check state order and topology")
    chart(
        src[0],
        [d["p"] for d in src],
        a.states,
        HOME / "review" / (valid(a.label) + ".jpg"),
        a.offset,
    )
