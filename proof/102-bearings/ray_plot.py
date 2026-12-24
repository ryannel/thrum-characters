"""Visual explanations of the fixed-ray projection test. Local data only."""

import numpy as np
from PIL import Image, ImageDraw
from plates import label, BG, MINT, INK, AMBER, MUTED
from harness.stage import invert, apply
from inspection.ray_motion import strip
from ray_tracks import STATES
import cv2

TITLES = ("Rest", "Smile", "AA", "EE", "Bite", "Lip contact")
COLORS = ("#a6cddf", "#ffbd77", "#e68797", "#d9a8ff", "#67d2b3", "#f3df86")
DARK = (28, 39, 48)
VIEWS = {
    "front": "Front",
    "right45": "Right turn",
    "right": "Right profile",
    "low": "Below",
    "left": "Left profile",
}


def crop(seq, j, k, center, extent, w, h):
    # All tiles of each row share a centre and size in registered pixels.
    # Pixel centres are integers including after the 2:1 change in resolution.
    with Image.open(seq.base[j].sources[k]) as img:
        src = np.asarray(img.convert("RGB"))
    y, x = np.indices((h, w))
    loc = np.c_[x.ravel(), y.ravel()]
    s = w / extent
    origin = center - 0.5 * (np.array([w, h]) - 1.0) / s
    reg = loc / s + origin
    raw = apply(invert(seq.transforms[j][k]), reg)
    if seq.known:
        raw = (raw + 0.5) * 0.5 - 0.5
    coords = raw.reshape(h, w, 2).astype("f")
    patch = cv2.remap(src, coords, None, cv2.INTER_LINEAR)
    return Image.fromarray(patch), lambda pt: tuple((pt - origin) * s)


def ring(d, xy, c, r=5):
    x, y = xy
    d.ellipse((x - r - 1, y - r - 1, x + r + 1, y + r + 1), outline=BG, width=4)
    d.ellipse((x - r, y - r, x + r, y + r), outline=c, width=2)


def scatter(img, x0, y0, w, h, title, coords, scale):
    d = ImageDraw.Draw(img)
    row = strip(coords[None])
    color = MINT if title == "Same 3D rig" else AMBER
    label(d, (x0, y0), title, 21, INK, True)
    label(
        d, (x0 + w - 207, y0), "Min. miss    %.2f px" % row.radius[0], 19, color, True
    )
    y0 += 36
    h -= 36
    d.rounded_rectangle((x0, y0, x0 + w, y0 + h), 7, fill=DARK)
    n = row.normal[0]
    if not np.isfinite(n).all():
        return
    t = np.array([n[1], -n[0]])
    c = np.nanmean(coords, axis=0)
    offset = c + n * (row.offset[0] - c @ n)
    center = np.array([x0 + w / 2, y0 + h / 2])

    def loc(v):
        return tuple(center + (v - c) * scale)

    span = 0.4 * min(w / max(abs(t[0]), 0.01), h / max(abs(t[1]), 0.01)) / scale
    d.line([loc(offset - t * span), loc(offset + t * span)], fill=MUTED, width=2)
    for j, u in enumerate(coords):
        if not np.isfinite(u).all():
            continue
        point = loc(u)
        foot = loc(u + n * (row.offset[0] - u @ n))
        d.line([point, foot], fill=COLORS[j], width=2)
        ring(d, point, COLORS[j], 6)
    bar = int(round(10 * scale))
    d.line((x0 + 16, y0 + h - 18, x0 + 16 + bar, y0 + h - 18), fill=INK, width=2)
    label(d, (x0 + 24 + bar, y0 + h - 28), "10 px", 14, MUTED)


def witness(photos, a, b, p, real, ctrl, N, med, labels):
    width = 1250
    img = Image.new("RGB", (width, 680), BG)
    d = ImageDraw.Draw(img)
    label(
        d,
        (22, 16),
        "One ray near the mouth     /     " + VIEWS[a] + " to " + VIEWS[b].lower(),
        26,
        INK,
        True,
    )
    label(
        d,
        (22, 56),
        "Top row uses the same registered pixel in every expression. The lower row follows it into the second camera.",
        18,
        MUTED,
    )
    ids = np.flatnonzero(np.isfinite(real).all(1))
    w = (width - 44) // len(ids)
    center = np.nanmean(real, axis=0)
    for i, j in enumerate(ids):
        x = 22 + w * i
        label(d, (x + 3, 92), TITLES[j], 19, COLORS[j], True)
        for k, pos, point, y in [(a, p, p, 122), (b, center, real[j], 249)]:
            tile, remap = crop(photos, j, k, pos, 2.0 * w, w - 4, 123)
            ring(ImageDraw.Draw(tile), remap(point), COLORS[j])
            img.paste(tile, (x, y))
    label(
        d,
        (22, 385),
        "One fixed pair of cameras requires all dots to lie on a straight line. Both plots use the same scale.",
        17,
        MUTED,
    )
    dim = np.max(
        [np.nanmax(np.abs(z - np.nanmean(z, axis=0)), axis=0) for z in [ctrl, real]],
        axis=0,
    )
    scale = min(6.0, 250 / max(dim[0], 1), 56 / max(dim[1], 1))
    scatter(img, 22, 423, 585, 187, "Same 3D rig", ctrl, scale)
    scatter(img, 640, 423, 585, 187, "Reference images", real, scale)
    label(
        d,
        (22, 623),
        f"Median across {N} shared mouth pixels    /    rig {med[1]:.2f} px    /    references {med[0]:.2f} px",
        19,
        INK,
        True,
    )
    label(
        d,
        (22, 651),
        "Smallest possible worst miss from any line. Matching and registration errors count too. "
        + labels,
        15,
        MUTED,
    )
    return img
