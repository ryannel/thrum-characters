"""Small loose objects and joinery, in metres. Work within each clear furniture zone."""

from math import cos, sin, pi
from random import Random
from .finish import patch
from .books import open_volume, flat
from .cloth import cord


def framed(s, x, y, z, w, h, accent, key=None):
    if not key:
        if s.level == "F0":
            key = "680640" if accent == "Velvet" else "680827"
        elif s.level == "F1":
            key = "435922" if w > 1.17 else "341075"
        else:
            key = "680640" if accent == "Rug" else "680827"
    aspect = {"435922": 1.273, "341075": 2.006, "680827": 1.441, "680640": 1.412}[key]
    h = min(h, w / aspect)
    w = min(w, h * aspect)
    s.select("Art", 0.0022)
    s.box("OldWalnut", x, y, z, w, 0.03, h)
    f = 0.886 if key == "435922" else 0.814
    s.box("IvoryPaint", x, y - 0.015, z, w - 0.058, 0.01, h - 0.058)
    for offset, material, t, depth in [
        (0.016, "OldWalnut", 0.033, 0.026),
        (0.035, "AgedBrass", 0.007, 0.03),
        (0.043, "OldWalnut", 0.012, 0.025),
    ]:
        for j in [-1, 1]:
            s.box(
                material,
                x + j * (w / 2 - offset),
                y - depth,
                z,
                t,
                0.027,
                h - 2 * offset + t,
            )
            s.box(
                material,
                x,
                y - depth,
                z + j * (h / 2 - offset),
                w - 2 * offset,
                t * 0.71,
                t,
            )
    a, b = w * f * 0.5, h * f * 0.5
    s.select("Prints")
    patch(
        s,
        "Print" + key,
        [
            (x - a, y - 0.021, z - b),
            (x + a, y - 0.021, z - b),
            (x + a, y - 0.021, z + b),
            (x - a, y - 0.021, z + b),
        ],
        ((0.01, 0.018), (0.99, 0.018), (0.99, 0.984), (0.01, 0.984)),
    )


def gallery(s, z):
    framed(s, 1.117, -0.038, z + 1.67, 0.757, 0.581, "Paper", "680827")
    framed(s, 2.067, -0.038, z + 1.67, 0.757, 0.581, "Paper", "680640")


def reading_lamp(s, x, y, z):
    s.select("ReadingLamp")
    s.turned(
        "AgedBrass",
        x,
        y,
        [
            (z, 0.142),
            (z + 0.026, 0.155),
            (z + 0.035, 0.147),
            (z + 0.042, 0.104),
            (z + 0.067, 0.078),
            (z + 0.086, 0.031),
            (z + 0.137, 0.029),
            (z + 0.151, 0.018),
            (z + 1.287, 0.014),
            (z + 1.316, 0.033),
            (z + 1.349, 0.029),
            (z + 1.416, 0.032),
        ],
        32,
    )
    for dz, r in [(0.052, 0.109), (0.142, 0.031), (1.286, 0.021), (1.345, 0.036)]:
        s.rod("CastIron", (x, y, z + dz), (x, y, z + dz + 0.007), r, 27)
    n = 114
    verts, faces = [], []
    for dz, r in [(1.26, 0.224), (1.578, 0.147)]:
        for j in range(n):
            phi = 2 * pi * j / n
            a = r + 0.01 * (j % 2)
            verts.append((x + a * cos(phi), y + a * sin(phi), z + dz))
    for j in range(n):
        k = (j + 1) % n
        faces.append((j, k, k + n, j + n))
    patch(s, "Shade", verts, None, faces)
    for dz, r in [(1.26, 0.229), (1.578, 0.152)]:
        cord(
            s,
            [
                (x + r * cos(j * pi / 30), y + r * sin(j * pi / 30), z + dz)
                for j in range(60)
            ],
            0.0046,
            "FumedOak",
        )
    s.light(x, y, z + 1.424, 18, 0.063)
    s.light(x, y, z + 1.226, 6, 0.118)
    for j in range(4):
        s.rod(
            "AgedBrass",
            (x, y, z + 1.346),
            (x + 0.144 * cos(j * pi / 2), y + 0.144 * sin(j * pi / 2), z + 1.576),
            0.0025,
            6,
        )
    # A switched cord runs behind the table, clear of the active doorway.
    for a, b in zip(
        [(x, y), (x - 0.13, y + 0.09), (0.315, y + 0.038)],
        [(x - 0.13, y + 0.09), (0.315, y + 0.038), (0.25, y + 0.11)],
    ):
        s.rod("CastIron", (*a, z + 0.007), (*b, z + 0.007), 0.004, 7)


def cup(s, x, y, z, mat="Ceramic"):
    s.select("StillLife")
    s.turned(
        mat,
        x,
        y,
        [
            (z, 0.043),
            (z + 0.004, 0.07),
            (z + 0.011, 0.081),
            (z + 0.014, 0.08),
            (z + 0.009, 0.064),
            (z + 0.007, 0.018),
        ],
        38,
    )
    h = z + 0.008
    s.turned(
        mat,
        x,
        y,
        [
            (h, 0.024),
            (h + 0.006, 0.026),
            (h + 0.01, 0.03),
            (h + 0.042, 0.044),
            (h + 0.066, 0.046),
            (h + 0.068, 0.045),
            (h + 0.068, 0.043),
            (h + 0.046, 0.042),
            (h + 0.012, 0.021),
        ],
        42,
    )
    s.rod("Tea", (x, y, h + 0.048), (x, y, h + 0.055), 0.0427, 44)
    for j in range(14):

        def p(a):
            return (
                x + 0.041 + 0.024 * sin(a * pi / 14),
                y,
                h + 0.038 + 0.021 * cos(a * pi / 14),
            )

        s.rod(mat, p(j), p(j + 1), 0.0037, 8)
    s.rod(
        "AgedBrass",
        (x - 0.048, y - 0.052, z + 0.014),
        (x + 0.083, y - 0.064, z + 0.018),
        0.0025,
        8,
    )
    s.oval("AgedBrass", x - 0.053, y - 0.051, z + 0.0138, 0.016, 0.009, 0.0023, 16)


def spectacles(s, x, y, z):
    s.select("Spectacles")
    for a in (-1, 1):
        cx = x + a * 0.034
        cord(
            s,
            [
                (
                    cx + 0.0274 * cos(k * pi / 16),
                    y + 0.024 * sin(k * pi / 16),
                    z + 0.003 + 0.002 * cos(k * pi / 16),
                )
                for k in range(32)
            ],
            0.00185,
            "CastIron",
        )
        s.rod(
            "AgedBrass",
            (cx + a * 0.028, y, z + 0.004),
            (x - a * 0.045, y + 0.015, z + 0.011),
            0.0014,
            6,
        )
    s.rod("AgedBrass", (x - 0.008, y, z + 0.003), (x + 0.008, y, z + 0.003), 0.00161, 6)


def sprig(s, x, y, z, scale=1, seed=5):
    """Thin tapered stems with curled leaves. Each blade has a raised midrib."""
    rng = Random(seed)
    for j in range(11):
        a = j * 2.399
        u, v = cos(a), sin(a)
        h = rng.uniform(0.15, 0.43) * scale
        reach = rng.uniform(0.104, 0.279) * scale
        old = (x, y, z)
        for k in range(1, 9):
            f = k / 8
            end = (
                x + u * reach * f**1.5,
                y + v * reach * f**1.5,
                z + h * f - reach * 0.58 * f**3,
            )
            s.rod("Stem", old, end, 0.0029 * scale * (1 - f * 0.47), 5)
            if k >= 3:
                q = a + (-1) ** k * rng.uniform(0.287, 1.93)
                dx, dy = cos(q), sin(q)
                length = rng.uniform(0.041, 0.114) * scale
                verts, faces = [], []
                for i in range(7):
                    c = i / 6
                    shape = (0.016 + sin(pi * c) ** 0.79) * length * 0.229
                    for e in (-1, 0, 1):
                        verts.append(
                            (
                                end[0] + c * dx * length - dy * e * shape,
                                end[1] + c * dy * length + dx * e * shape,
                                end[2]
                                + length * (0.45 * c - 0.56 * c * c)
                                + shape * (0.25 * e - 0.17 * abs(e)),
                            )
                        )
                    if i == 0:
                        continue
                    a0 = (i - 1) * 3
                    for b in (a0, a0 + 1):
                        faces.append((b, b + 3, b + 4, b + 1))
                patch(
                    s,
                    rng.choice(["OliveLeaf", "DarkLeaf", "FreshLeaf"]),
                    verts,
                    None,
                    faces,
                    True,
                )
            old = end


def vase(s, x, y, z, a=1):
    s.select("StillLife")
    s.turned(
        "Celadon",
        x,
        y,
        [
            (z + h * a, r * a)
            for h, r in [
                (0, 0.046),
                (0.01, 0.048),
                (0.037, 0.061),
                (0.084, 0.071),
                (0.118, 0.065),
                (0.167, 0.041),
                (0.179, 0.025),
                (0.229, 0.026),
                (0.237, 0.029),
                (0.24, 0.02),
                (0.224, 0.018),
            ]
        ],
        36,
    )
    sprig(s, x, y, z + 0.224 * a, a * 0.653)


def sitting(s, z):
    table = z + 0.447
    reading_lamp(s, 0.602, 1.60, z + 0.017)
    open_volume(s, 1.944, 1.409, table, -1.37, 0.338, 0.24)
    cup(s, 2.203, 1.563, table)
    h = table
    for i in range(2):
        h += flat(
            s,
            1.426,
            1.322,
            h,
            0.198,
            0.257,
            0.027 + 0.01 * i,
            -0.023 - 0.132 * i,
            12 + 7 * i,
        )
    spectacles(s, 1.445, 1.324, h + 0.002)
    vase(s, 1.478, 1.621, table, 0.72)
    s.select("Panels", 0.0018)
    # Mouldings and panel reveals on the uninterrupted living-room walls.
    for name in ("west", "back"):
        length = 2.69 if name == "west" else s.plan.inner - 0.423
        a, b = (
            ((0.232, 0.303), (0.232, 3.027))
            if name == "west"
            else ((0.267, 3.059), (3.27, 3.059))
        )
        with s.along(a, b):
            for h, d, t in [
                (0.082, 0.036, 0.16),
                (0.179, 0.023, 0.023),
                (0.782, 0.019, 0.016),
                (0.81, 0.032, 0.039),
                (0.833, 0.039, 0.009),
            ]:
                s.box("IvoryPaint", length / 2, -0.5 * d, z + h, length, d, t)
            n = 4 if length > 2.3 else 3
            for i in range(n):
                u = length * (i + 0.5) / n
                for j in (-1, 1):
                    s.box(
                        "IvoryPaint",
                        u + j * (length / (2 * n) - 0.066),
                        -0.007,
                        z + 0.479,
                        0.019,
                        0.014,
                        0.446,
                    )
                    s.box(
                        "IvoryPaint",
                        u,
                        -0.007,
                        z + 0.479 + j * 0.217,
                        length / n - 0.14,
                        0.014,
                        0.018,
                    )


def plant(s, x, y, z, size):
    s.select("Plants")
    s.turned(
        "Earthenware",
        x,
        y,
        [
            (z + a * size, b * size)
            for a, b in [
                (0, 0.086),
                (0.012, 0.094),
                (0.16, 0.13),
                (0.174, 0.141),
                (0.209, 0.14),
                (0.21, 0.114),
                (0.183, 0.113),
            ]
        ],
        28,
    )
    s.rod(
        "Calfskin", (x, y, z + 0.178 * size), (x, y, z + 0.192 * size), 0.116 * size, 24
    )
    sprig(s, x, y, z + 0.193 * size, size * 1.14, round(x * 100 + y * 1000))


def shop(s, z, top):
    s.select("Mouldings", 0.002)
    for a in (0.271, s.plan.stair_x - 0.118):
        for h, w, d in [
            (top - 0.072, 0.062, 0.107),
            (top - 0.118, 0.045, 0.043),
            (top - 0.144, 0.028, 0.029),
            (top - 0.169, 0.021, 0.015),
        ]:
            s.box("IvoryPaint", a, 4.522, h, w, 8.207, d)
    for h, w in ((top - 0.068, 0.112), (top - 0.126, 0.039), (top - 0.164, 0.028)):
        s.box(
            "IvoryPaint", s.plan.stair_x / 2, 8.622, h, s.plan.stair_x - 0.485, 0.087, w
        )
    h = z + 1.103
    flat(s, 3.503, 3.395, h, 0.24, 0.192, 0.041, -0.052, 19)
    flat(s, 3.482, 3.395, h + 0.042, 0.238, 0.192, 0.034, 0.028, 28)
    cup(s, 3.288, 3.469, h, "Celadon")
    s.select("Scribe")
    for j in range(6):
        phi = j * pi / 3
        s.rod(
            "OldWalnut",
            (3.693, 2.507, h + 0.005),
            (
                3.693 + 0.034 * cos(phi),
                2.507 + 0.034 * sin(phi),
                h + 0.216 + 0.016 * sin(phi),
            ),
            0.0043,
            6,
        )
    s.turned(
        "AgedBrass",
        3.693,
        2.507,
        [(h, 0.042), (h + 0.119, 0.047), (h + 0.119, 0.04), (h + 0.021, 0.033)],
        20,
    )
