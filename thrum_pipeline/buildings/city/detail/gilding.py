"""Coupled finishing patterns. Band stations in the atlas drive raised leather on the mesh."""

from math import cos, sin, pi
from random import Random
import cv2
import numpy as np
from PIL import Image, ImageDraw
from .bindings import edition, centered, ornament
from .library import emit

NX, NY = 16, 4
W, H = 192, 1024
MARGIN = 0.012


def bands(index):
    """From the tail to the head, measured on the finished cover height."""
    return (
        (0.149, 0.341, 0.534, 0.752, 0.901),
        (0.116, 0.317, 0.55, 0.788),
        (0.172, 0.374, 0.563, 0.762),
        (0.113, 0.29, 0.474, 0.713, 0.88),
        (0.155, 0.387, 0.682, 0.841),
        (0.153, 0.37, 0.571, 0.772, 0.92),
    )[index % 6]


def plate(index):
    rng = Random(index + 7709)
    b = sorted([0.029] + [1 - t for t in bands(index)] + [0.971])
    title, author, base = edition(index)
    title = title.split("|")
    panel = rng.choice(
        ["52251c", "432b24", "321d15", "662119", "3a1c16", "1a241d", "37291c"]
    )
    jacket = rng.randrange(7)
    layers = Image.new("RGB", (W, H), "#" + base)
    ink = Image.new("L", (W, H))
    letter = ImageDraw.Draw(ink)
    ground = ImageDraw.Draw(layers)

    def py(t):
        return round(H * (MARGIN + (1 - 2 * MARGIN) * t))

    def rule(t, width=2, l=4, r=W - 4):
        y = py(t)
        letter.line((l, y, r, y), 255, width)

    def florets(x, y, r):
        for j in range(6):
            a = pi * j / 3
            ornament(letter, x + r * cos(a), y + r * sin(a), 0.325 * r, 241)
        ornament(letter, x, y, 0.681 * r, 240)
        if index % 3 == 0:
            letter.ellipse(
                [x - 0.783 * r, y - 0.783 * r, x + 0.783 * r, y + 0.783 * r],
                outline=240,
                width=1,
            )

    for i, t in enumerate(b):
        for sign in (-1, 1):
            rule(t + sign * 0.012, width=2)
            if jacket in (1, 2, 4):
                rule(t + sign * 0.017, width=1)
        if jacket in (0, 5):
            rule(t, width=2)
    for j, (top, bottom) in enumerate(zip(b, b[1:])):
        center = py((top + bottom) / 2)
        height = py(bottom) - py(top)
        if j == 1:
            if jacket not in (2, 6):
                ground.rectangle(
                    (0, py(top + 0.011), W, py(bottom - 0.011)), fill="#" + panel
                )
            gaps = min(36, (height - 52) / len(title))
            for line, word in enumerate(title):
                y = center + (line - (len(title) - 1) / 2) * gaps
                centered(
                    letter,
                    (W / 2, y),
                    word,
                    W * 0.764,
                    round(gaps * 0.98),
                    248,
                    1 if index % 4 == 0 else 0,
                )
            for sign in (-1, 1):
                y = center + sign * ((len(title) - 1) * gaps / 2 + 25)
                if abs(y - center) < height / 2 - 21:
                    letter.line((65, y, 127, y), 220, 1)
        elif j == 2:
            if jacket in (1, 4, 5):
                ground.rectangle(
                    (0, py(top + 0.012), W, py(bottom - 0.012)), fill="#2c2720"
                )
            centered(letter, (W / 2, center - 16), author, W * 0.69, 27, 246)
            if index % 3 == 0:
                ornament(letter, W * 0.5, center + 22, 13, 220)
            else:
                centered(
                    letter,
                    (W / 2, center + 17),
                    "VOL.  " + rng.choice(["I", "II", "III", "IV", "V", "VI"]),
                    102,
                    17,
                    221,
                )
        elif j == len(b) - 2:
            if index % 5 == 1:
                ground.rounded_rectangle(
                    (47, center - 39, W - 47, center + 37), 4, fill="#c0b49a"
                )
                centered(
                    ground,
                    (W * 0.5, center - 14),
                    "Shelf " + str(index % 11 + 1),
                    83,
                    15,
                    "#2d261e",
                    2,
                )
                centered(
                    ground,
                    (W * 0.5, center + 14),
                    str(index * 13 + 1),
                    74,
                    18,
                    "#2d261e",
                )
            else:
                centered(
                    letter,
                    (W * 0.5, center + 6),
                    str(1803 + (index * 7) % 105),
                    77,
                    22,
                    242,
                )
                if height > 137:
                    centered(
                        letter, (W * 0.5, center - 23), "L O N D O N", 104, 14, 230
                    )
        elif jacket in (0, 1, 2, 4, 5):
            if height >= 122:
                if index % 3 == 0 or j != 0:
                    florets(W * 0.5, center, min(height * 0.233, 36))
                else:
                    ornament(letter, W * 0.5, center, 26, 249)
                if jacket in (2, 4):
                    left, right = 17, W - 17
                    yy = py(top) + 24
                    ry = py(bottom) - 24
                    letter.rounded_rectangle(
                        (left, yy, right, ry), 10, outline=212, width=1
                    )
                    for x in (left + 14, right - 14):
                        for y in (yy + 14, ry - 14):
                            ornament(letter, x, y, 8, 232)
        elif height > 90:
            ornament(letter, W * 0.5, center, 13, 233)
    return np.asarray(layers), np.asarray(ink)


def generate(out):
    """Leather grain modulates pigment, fine normal and roughness independently."""
    rng = np.random.default_rng(81441)
    height, width = H * NY, W * NX
    images = [np.zeros((height, width, 3), np.uint8) for _ in range(3)]

    def read(key):
        return cv2.imread(str(out / f"Leather037_{key}.jpg")).astype(np.float32) / 255

    leather = read("C").mean(2)
    source_n = read("N")[:, :, ::-1] * 2 - 1
    source_r = read("M")[:, :, 1]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xx /= W
    yy /= H
    edge = np.exp(-np.minimum(xx, 1 - xx) * 22) + 1.2 * np.exp(
        -np.minimum(yy, 1 - yy) * 88
    )

    def noise(u, v):
        return cv2.resize(
            rng.standard_normal((v, u), np.float32),
            (W, H),
            interpolation=cv2.INTER_CUBIC,
        )

    for i in range(NX * NY):
        pigment, gilt = plate(i)
        ix = (i * 383) % 1024
        iy = (i * 137) % 1024
        rows = np.arange(iy, iy + H) % 1024
        cols = np.arange(ix, ix + W) % 1024
        tex = np.ix_(rows, cols)
        grain = leather[tex]
        n = source_n[tex]
        r = source_r[tex]
        crack = np.maximum(0, (grain.mean() - grain) * 6)
        smudge = noise(5, 15)
        fiber = noise(60, 300)
        fine = noise(W, H)
        abrasion = np.clip(
            (edge + 0.18 * np.maximum(0, smudge)) * (0.45 + fiber * 0.24 + 0.24 * fine),
            0,
            0.87,
        )
        patina = (
            1 + smudge * 0.068 + noise(24, 128) * 0.046 + fiber * 0.038 + fine * 0.03
        )
        varnish = np.clip(1 + 0.642 * (grain / grain.mean() - 1), 0.62, 1.3)
        color = pigment.astype(np.float32) * (varnish * patina)[:, :, None]
        color += abrasion[:, :, None] * np.float32([88, 76, 45])
        ink = (gilt / 255) * np.clip(
            1 - crack * 0.85 - 0.046 * abs(fine) - 0.51 * abrasion, 0.18, 1
        )
        color = (
            color * (1 - ink[:, :, None])
            + np.float32([239, 194, 119]) * ink[:, :, None]
        )
        # Shallow impressed strokes and fine scratches. Wide ribs are geometry.
        emboss = -cv2.GaussianBlur(ink.astype(np.float32), (5, 5), 0.72)
        nx = n[:, :, 0] * 0.91 - 0.63 * np.gradient(emboss, axis=1)
        ny = n[:, :, 1] * 0.91 + 0.63 * np.gradient(emboss, axis=0)
        norm = np.sqrt(nx * nx + ny * ny + 1)
        normal = np.stack([1 / norm, ny / norm, nx / norm], axis=2) * 127.5 + 127.5
        orm = (
            np.stack(
                [
                    ink * 0.827,
                    np.clip(
                        0.229 + r * 0.57 + abrasion * 0.22 - 0.2 * ink, 0.247, 0.86
                    ),
                    np.ones_like(ink),
                ],
                axis=-1,
            )
            * 255
        )
        row, col = divmod(i, NX)
        for img, v in zip(images, [color[:, :, ::-1], normal, orm], strict=True):
            img[row * H : (row + 1) * H, col * W : (col + 1) * W] = np.clip(
                v, 0, 255
            ).astype(np.uint8)
    for name, pixels in zip(["C", "N", "M"], images, strict=True):
        emit(out, "Spine_" + name, pixels, 95 if name == "C" else 91)
    # Fine streaks run in the paper direction. Use the same UV orientation on
    # the lightly stained top and concave fore edge of each text block.
    n = 1024
    curl = np.arange(n, dtype=np.float32)[None, :] * 0.007
    line = rng.standard_normal((n, 1), np.float32) * 7
    line[::15] -= 32
    line += rng.standard_normal((n, 1), np.float32) * 6
    mote = rng.standard_normal((n, n), np.float32)
    mottled = cv2.resize(
        rng.standard_normal((15, 18), np.float32), (n, n), interpolation=cv2.INTER_CUBIC
    )
    edge = (
        line
        + 2.6 * np.sin(curl)
        + mote * 4.3
        + mottled * 7.9
        - np.maximum(0, mote - 2.46) * 59
    )
    emit(
        out,
        "Deckle",
        np.clip(edge[:, :, None] + [109, 145, 172], 0, 255).astype(np.uint8),
        94,
    )
