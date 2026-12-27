"""Board-and-batten construction and divided rectangular lights."""

from math import ceil

from .section import outline


def casing(s, a, name):
    x, z, w, h = (a[k] for k in ("center", "sill", "width", "height"))
    s.select(name + ".Casing", 0.003)
    for sign in (-1, 1):
        s.box(
            "Ivory",
            x + sign * (w / 2 + 0.065),
            -0.047,
            z + h / 2,
            0.13,
            0.094,
            h + 0.012,
        )
    s.box("Ivory", x, -0.052, z + h + 0.072, w + 0.32, 0.105, 0.144)
    s.box("Ivory", x, -0.072, z + h + 0.155, w + 0.4, 0.145, 0.035)
    if a["kind"] == "window":
        s.box("Ivory", x, 0.075, z - 0.052, w + 0.31, 0.42, 0.104)


def sash(s, a, name):
    x, z, w, h = (a[k] for k in ("center", "sill", "width", "height"))
    s.select(name + ".Glass")
    s.mesh("Glazing", [(u, 0.17, v) for u, v in outline(a)], [(0, 1, 2, 3)])
    s.select(name + ".Iron", 0.002)
    for sign in (-1, 1):
        s.box("Ivory", x + sign * (w / 2 - 0.022), 0.075, z + h / 2, 0.044, 0.21, h)
        s.box(
            "Ivory",
            x,
            0.075,
            z + h / 2 + sign * (h / 2 - 0.022),
            w - 0.088,
            0.21,
            0.044,
        )
    s.box("Iron", x, 0.158, z + h / 2, 0.033, 0.055, h - 0.08)
    for i in range(1, 4):
        s.box("Iron", x, 0.155, z + h * i / 4, w - 0.08, 0.054, 0.03)


def cladding(s, half, gable, openings):
    """Split each batten at the casings it crosses. Keep grain vertical inside and out."""
    s.select("Cladding." + s.side, 0.002)
    edge = half if gable else s.b
    for sign in (-1, 1):
        s.box(
            "Ivory",
            sign * (edge - 0.095),
            -0.043,
            (s.e + 0.29) / 2,
            0.19,
            0.09,
            s.e - 0.29,
        )
    n = ceil(2 * half / 0.215)
    for j in range(1, n):
        x = half * (2 * j / n - 1)
        if abs(x) > edge - 0.2:
            continue
        top = s.e + (s.rise * (1 - abs(x) / half) if gable else 0)
        low = 0.30
        for a in sorted(openings, key=lambda a: a["sill"]):
            if abs(a["center"] - x) < a["width"] / 2 + 0.15:
                limit = a["sill"] - 0.104
                if limit > low:
                    s.box(
                        "Oxide", x, -0.018, (limit + low) / 2, 0.042, 0.036, limit - low
                    )
                low = a["sill"] + a["height"] + 0.17
        if top > low:
            s.box("Oxide", x, -0.018, (top + low) / 2, 0.042, 0.036, top - low)
    if gable:
        s.box("Oxide", 0, -0.045, s.e - 0.028, 2 * half - 0.3, 0.07, 0.092)
    lo = -edge
    for a in openings:
        if a["kind"] == "door":
            hi = a["center"] - a["width"] / 2 - 0.13
            s.box("Limestone", (lo + hi) / 2, -0.024, 0.15, hi - lo, 0.048, 0.3)
            lo = hi + a["width"] + 0.26
    s.box("Limestone", (lo + edge) / 2, -0.024, 0.15, edge - lo, 0.048, 0.30)


def seams(s):
    s.select("Roof.Seams", 0.002)
    n = ceil((2 * s.b + 0.58) / 0.72)
    for j in range(n + 1):
        y = (s.b + 0.29) * (2 * j / n - 1)
        for sign in (-1, 1):
            s.bar(
                "Zinc",
                (0, s.e + s.rise + 0.199),
                (sign * (s.a + 0.345), s.e + 0.199 - s.rise * 0.345 / s.a),
                y,
                0.046,
                0.026,
            )
