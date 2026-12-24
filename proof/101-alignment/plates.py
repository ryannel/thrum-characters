"""Private comparison plates with common cameras, display gains and spatial extent."""

import numpy as np
from PIL import Image, ImageDraw
from studio import image, font
from inspection.measure import chord
from response100 import PALETTE

BG = (18, 25, 32)
INK = (232, 235, 233)
MUTED = (166, 186, 197)
MINT = (108, 214, 188)
AMBER = (255, 185, 114)


def label(d, xy, s, size=17, c=INK, bold=False):
    d.text(xy, s, fill=c, font=font(size, bold))


def clay(f, step, light=-38):
    labels = np.array([0, 0, 1, 2, 3, 4, 4, 5, 6])
    col = PALETTE[labels[f.part]]
    return image((f.hit, f.bary, f.depth, f.normal, 1.0 / step), light=light, base=col)


def color(a, valid, scale, scheme):
    out = np.stack(
        [np.interp(a, scale, k) for k in np.array(scheme).T], axis=-1
    ).astype("u1")
    out[~valid] = BG
    return Image.fromarray(out)


def angle(a, valid):
    return color(
        chord(a),
        valid,
        [0.0, 3.0, 9.0, 17.0, 30.0],
        [(36, 44, 55), (36, 70, 88), (32, 133, 145), (109, 208, 178), (251, 221, 135)],
    )


def depth(z, valid):
    return color(
        z,
        valid,
        [-8.0, -3.0, 0.0, 3.0, 8.0],
        [(89, 177, 242), (64, 106, 162), (45, 51, 60), (178, 113, 74), (255, 196, 110)],
    )


def patch(pair):
    zone = pair.regions.ids
    yp, xp = np.where(
        (zone > 0)
        & ~np.isin(
            zone,
            [pair.regions.names.index(k) + 1 for k in ["neck.L", "neck.R", "cranium"]],
        )
    )
    x0, y0 = np.percentile(xp, 0.4), np.percentile(yp, 0.2)
    x1, y1 = np.percentile(xp, 99.6), np.percentile(yp, 99.8)
    w = max(x1 - x0, (y1 - y0) / 1.15) * 1.15
    center = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5])
    return tuple(
        np.rint(
            [
                *(center - w * np.array([0.5, 0.575])),
                *(center + w * np.array([0.5, 0.575])),
            ]
        ).astype(int)
    )


def plate(pair, frames, m, subject, stage, width=332):
    size = (width, round(1.15 * width))
    w, h = size
    row1 = [
        Image.fromarray(pair.rest),
        Image.fromarray(pair.live),
        angle(m["ref_normal"], m["overlap"]),
        depth(m["ref_z"], m["overlap"]),
    ]
    row2 = [clay(q, pair.plane.step) for q in frames] + [
        angle(m["mesh_normal"], m["overlap"]),
        depth(m["mesh_z"], m["overlap"]),
    ]
    rect = patch(pair)
    canvas = Image.new("RGB", (4 * w + 54, 2 * h + 172), BG)
    d = ImageDraw.Draw(canvas)
    label(
        d,
        (16, 12),
        subject + "    /    " + pair.name.upper() + "    ·    " + pair.bearing,
        24,
        INK,
        True,
    )
    label(d, (2 * w + 30, 17), "Change from rest     /     matched camera", 18, MUTED)
    for i, desc in enumerate(
        ["Rest", "Expression", "Surface turn    0 – 30°", "Depth    −8 to +8 mm"]
    ):
        label(d, (16 + i * (w + 7), 55), desc, 17, INK, True)
    for j, row in enumerate([row1, row2]):
        y = 82 + j * (h + 9)
        for i, col in enumerate(row):
            canvas.paste(
                col.crop(rect).resize(size, Image.Resampling.LANCZOS),
                (16 + i * (w + 7), y),
            )
        name = "REFERENCE" if j == 0 else "MESH   " + stage
        d.rectangle(
            (16, y, 33 + d.textlength(name, font=font(14, True)), y + 25), fill=BG
        )
        label(d, (23, y + 4), name, 14, MINT if j == 0 else AMBER, True)
    y = 2 * h + 104
    label(d, (16, y), "Teal to yellow    Larger changes in angle", 16, MINT)
    label(d, (2 * w + 32, y), "Blue    Away from camera", 16, (126, 193, 245))
    label(d, (3 * w + 32, y), "Gold    Toward camera", 16, AMBER)
    label(
        d,
        (16, y + 29),
        "Top row uses estimated normals and depth. Bottom row uses evaluated vertices. Dark background marks excluded or unavailable samples.",
        15,
        MUTED,
    )
    return canvas
