"""A single-storey masonry hall kit with a continuous loft and walkable interior."""

from math import ceil, pi

from . import studio, timber
from .joinery import arch, door, window
from .section import Assembly, SIDES, outline

THICKNESS = 0.34


def wall(s, side):
    s.side = side
    gable = side in ("front", "rear")
    half = s.a if gable else s.b - THICKNESS
    openings = s.spec["walls"][side]
    profile = [(-half, 0), (half, 0), (half, s.e)]
    if gable:
        profile.append((0, s.e + s.rise))
    profile.append((-half, s.e))
    s.select("Shell." + side)
    s.prism(
        "Oxide" if s.timber else "Brick",
        profile,
        0,
        THICKNESS,
        [outline(a) for a in openings],
    )
    for i, a in enumerate(openings):
        name = f"{side}.{a['kind']}.{i}"
        (timber.casing if s.timber else arch)(s, a, name)
        glazing = timber.sash if s.timber else window
        (door if a["kind"] == "door" else glazing)(s, a, name)
    if s.timber:
        timber.cladding(s, half, gable, openings)
        return

    s.select("Masonry." + side, 0.004)
    cuts = sorted(
        (o["center"] - o["width"] / 2, o["center"] + o["width"] / 2)
        for o in openings
        if o["kind"] == "door"
    )
    lo = -half
    for hi, after in [*cuts, (half, half)]:
        s.box("Brick", (lo + hi) / 2, -0.028, 0.24, hi - lo, 0.056, 0.48)
        s.box("Red", (lo + hi) / 2, -0.043, 0.495, hi - lo, 0.086, 0.04)
        lo = after
    for a in openings:
        if a["kind"] != "window":
            continue
        x = a["center"]
        s.box("Russet", x, -0.06, 0.231, 0.27, 0.016, 0.144)
        for k in range(5):
            s.box("Iron", x, -0.071, 0.19 + k * 0.021, 0.208, 0.009, 0.009)
    if gable:
        for sign in (-1, 1):
            u = sign * (half - 0.24)
            s.box("Brick", u, -0.069, s.e / 2, 0.48, 0.138, s.e)
            s.box("Limestone", u, -0.1, 0.24, 0.52, 0.20, 0.48)
            for k in range(2):
                s.bar(
                    "Red",
                    (0, s.e + s.rise - 0.13 - 0.09 * k),
                    (sign * half, s.e - 0.13 - 0.09 * k),
                    -0.04 + 0.023 * k,
                    0.082,
                    0.08 - 0.046 * k,
                )
        return
    for k in range(3):
        s.box(
            "Brick",
            0,
            -0.055 + 0.017 * k,
            s.e - 0.055 - 0.08 * k,
            2 * s.b,
            0.11 - 0.034 * k,
            0.085,
        )
    bays = sorted(o["center"] for o in openings if o["kind"] != "round")
    for x in [-s.b + 0.25, *[(a + b) / 2 for a, b in zip(bays, bays[1:])], s.b - 0.25]:
        s.box("Brick", x, -0.084, s.e / 2, 0.43, 0.168, s.e)
        s.box(
            "Limestone" if abs(x) > s.b - 0.3 else "Brick",
            x,
            -0.12,
            0.24,
            0.48,
            0.24,
            0.48,
        )
        if abs(x) < half:
            s.box("Brick", x, THICKNESS + 0.07, s.e / 2, 0.38, 0.14, s.e)
            s.box("Limestone", x, THICKNESS + 0.08, s.e - 0.24, 0.44, 0.17, 0.18)
    s.select("Rain." + side, 0.002)
    s.rod(
        "Iron",
        (-s.b - 0.25, -0.36, s.e - 0.16),
        (s.b + 0.25, -0.36, s.e - 0.16),
        0.075,
        20,
    )
    for sign in (-1, 1):
        x = sign * (s.b - 0.585)
        path = [
            (-0.36, s.e - 0.16),
            (-0.36, s.e - 0.29),
            (-0.089, s.e - 0.51),
            (-0.089, 0.64),
            (-0.163, 0.49),
            (-0.163, 0.21),
            (-0.31, 0.1),
        ]
        for (u, z), (v, t) in zip(path, path[1:]):
            s.rod("Iron", (x, u, z), (x, v, t), 0.052)
        for z in (0.7, 1.98, s.e - 0.59):
            s.rod("Iron", (x, -0.089, z - 0.028), (x, -0.089, z + 0.028), 0.067)
            s.box("Iron", x, -0.028, z, 0.17, 0.06, 0.05)


def roof(s):
    s.side = None
    a, b, e, top = s.a, s.b, s.e, s.e + s.rise
    slope = s.rise / a
    s.select("Roof.Slates", 0.003)
    outer = a + 0.345
    for sign in (-1, 1):
        s.prism(
            "Zinc" if s.timber else "Slate",
            [
                (0, top + 0.102),
                (sign * outer, top + 0.102 - slope * outer),
                (sign * outer, top + 0.186 - slope * outer),
                (0, top + 0.186),
            ],
            -b - 0.29,
            b + 0.29,
        )
        s.prism(
            "Boards",
            [
                (0, top + 0.044),
                (sign * outer, top + 0.044 - slope * outer),
                (sign * outer, top + 0.102 - slope * outer),
                (0, top + 0.102),
            ],
            -b - 0.28,
            b + 0.28,
        )
    if s.timber:
        timber.seams(s)
    else:
        # Projecting lips at the exposed edges of the slate courses. The physical
        # run matches the UV pitch on the sloping roof, including partial eaves.
        s.select("Roof.Courses")
        pitch = 0.16 / (1 + slope**2) ** 0.5
        for sign in (-1, 1):
            for row in range(ceil(outer / pitch)):
                u, v = row * pitch, min(outer, (row + 1) * pitch)
                if v - u < 0.003:
                    continue
                z0, z1 = top + 0.185 - slope * u, top + 0.185 - slope * v
                s.prism(
                    "Slate",
                    [
                        (sign * u, z0),
                        (sign * v, z1),
                        (sign * v, z1 + 0.015),
                        (sign * u, z0 + 0.003),
                    ],
                    -b - 0.292,
                    b + 0.292,
                )
    s.select("Structure.Plate", 0.002)
    for sign in (-1, 1):
        s.box("Oak", sign * (a - 0.18), 0, e + 0.016, 0.32, 2 * b - 0.68, 0.105)
        s.bar("Oak", (0, top - 0.012), (sign * a, e - 0.012), -b + 0.16, 0.14, 0.32)
        s.bar("Oak", (0, top - 0.012), (sign * a, e - 0.012), b - 0.16, 0.14, 0.32)
    s.select("Roof.Trim", 0.003)
    for sign in (-1, 1):
        s.box("Ivory", sign * (a + 0.28), 0, e - 0.126, 0.095, 2 * b + 0.56, 0.169)
        for end in (-1, 1):
            s.bar(
                "Ivory",
                (0, top + 0.068),
                (sign * (a + 0.36), e + 0.068 - slope * 0.36),
                end * (b + 0.27),
                0.19,
                0.084,
            )
            s.bar(
                "Limestone",
                (0, top + 0.145),
                (sign * (a + 0.36), e + 0.145 - slope * 0.36),
                end * (b + 0.305),
                0.046,
                0.058,
            )
    for end in (-1, 1):
        s.prism(
            "Ivory",
            [
                (-0.145, top + 0.035),
                (0, top - 0.116),
                (0.145, top + 0.035),
                (0, top + 0.163),
            ],
            end * (b + 0.32) - 0.018,
            end * (b + 0.32) + 0.018,
        )
    n = ceil((2 * b + 0.6) / 0.46)
    for i in range(n):
        y = -b - 0.3 + i * (2 * b + 0.6) / n
        s.band(
            "Ridge",
            0,
            top + 0.141,
            0.078,
            0.115,
            0,
            pi,
            y,
            y + (2 * b + 0.6) / n - 0.003,
            12,
        )

    s.select("Structure.Rafters", 0.004)
    n = ceil((2 * b - 0.85) / 0.55)
    for i in range(n + 1):
        y = -b + 0.425 + (2 * b - 0.85) * i / n
        for sign in (-1, 1):
            s.bar(
                "Oak",
                (0, top - 0.045),
                (sign * (a - 0.23), e - 0.045 + slope * 0.23),
                y,
                0.156,
                0.085,
            )
    s.box("Oak", 0, 0, top - 0.118, 0.19, 2 * b - 0.68, 0.31)
    for k in range(1, max(2, round(2 * b / 2.7))):
        y = -b + 2 * b * k / max(2, round(2 * b / 2.7))
        s.select(f"Structure.Truss.{k}", 0.006)
        s.box("Oak", 0, y, e - 0.37, 2 * a - 0.52, 0.205, 0.25)
        s.box("Oak", 0, y, (e + top - 0.49) / 2, 0.186, 0.19, s.rise + 0.25)
        for sign in (-1, 1):
            s.bar(
                "Oak",
                (0, top - 0.22),
                (sign * (a - 0.39), e - 0.22 + slope * 0.39),
                y,
                0.205,
                0.18,
            )
            s.bar(
                "Oak",
                (sign * 0.04, e - 0.295),
                (sign * 0.5 * a, top - 0.26 - s.rise * 0.5),
                y,
                0.127,
                0.146,
            )
        s.box("Iron", 0, y, e - 0.365, 0.127, 0.224, 0.28)
        s.rod("Iron", (0, y - 0.125, e - 0.35), (0, y + 0.125, e - 0.35), 0.034)


def interior(s):
    a, b, f = s.a, s.b, s.floor
    s.select("Structure.Deck", 0.002)
    n = ceil((2 * a - 0.68) / 0.165)
    step = (2 * a - 0.68) / n
    s.box("Oak", 0, 0, (f - 0.06) / 2, 2 * a - 0.68, 2 * b - 0.68, f - 0.06)
    for i in range(n):
        x = -a + 0.34 + step * (i + 0.5)
        y = -b + 0.34
        while y < b - 0.34:
            end = min(b - 0.34, y + (1.33 + (i % 3) * 0.95 if y == -b + 0.34 else 3.28))
            s.box("Floor", x, (y + end) / 2, f - 0.03, step - 0.002, end - y, 0.06)
            y = end
    if not s.timber:
        hearth(s)
    bench(s)
    if s.spec.get("furnished", True):
        studio.shelves(s)
        studio.drafting(s)


def hearth(s):
    b, f = s.b, s.floor
    s.select("Hearth.Stack", 0.004)
    y = b - 0.82
    top = s.e + s.rise + 0.83

    # Four-sided chimney with a recessed flue, including the cap courses.
    def ring(material, outer, z, h):
        bore = 0.43
        t = (outer - bore) / 2
        for sign in (-1, 1):
            s.box(material, sign * (outer - t) / 2, y, z, t, outer, h)
            s.box(material, 0, y + sign * (outer - t) / 2, z, bore, t, h)

    ring("Brick", 0.75, (top - 0.14 + 3.12) / 2, top - 0.14 - 3.12)
    for z, w, h in [
        (top - 0.52, 0.86, 0.12),
        (top - 0.10, 0.87, 0.10),
        (top, 0.81, 0.10),
    ]:
        ring("Russet", w, z, h)
    s.box("Iron", 0, y, top - 0.62, 0.43, 0.43, 0.01)
    s.select("Roof.Flashing", 0.002)
    for side in (-1, 1):
        s.box("Ridge", side * 0.396, y, top - 0.91, 0.06, 0.86, 0.27)
        s.prism(
            "Ridge",
            [
                (-0.41, top - 1.11),
                (0, top - 0.86),
                (0.41, top - 1.11),
                (0.41, top - 0.85),
                (0, top - 0.64),
                (-0.41, top - 0.85),
            ],
            y + side * 0.38 - 0.025,
            y + side * 0.38 + 0.025,
        )
    s.select("Hearth.Stack", 0.004)
    s.box("Brick", 0, y, (3.18 + f) / 2, 1.52, 0.74, 3.18 - f)
    for i in range(4):
        s.box("Brick", 0, y, 3.22 + i * 0.085, 1.4 - i * 0.19, 0.74, 0.085)
    s.box("Limestone", 0, y - 0.64, f + 0.046, 1.65, 1.04, 0.092)
    s.box("Iron", 0, y - 0.69, f + 0.5, 0.67, 0.5, 0.75)
    s.box("Ridge", 0, y - 0.954, f + 0.5, 0.53, 0.04, 0.5)
    for sign in (-1, 1):
        for end in (-1, 1):
            s.box(
                "Iron",
                sign * 0.26,
                y - 0.69 + end * 0.185,
                f + 0.108,
                0.065,
                0.063,
                0.078,
            )
        s.box("Ridge", 0, y - 0.69, f + 0.5 + sign * 0.363, 0.73, 0.56, 0.052)
    s.box("Iron", 0, y - 0.98, f + 0.5, 0.43, 0.02, 0.4)
    for i in range(-2, 3):
        s.box("Ridge", 0.075 * i, y - 1.0, f + 0.5, 0.016, 0.027, 0.41)
    s.rod("Brass", (0.17, y - 1.015, f + 0.5), (0.27, y - 1.015, f + 0.5), 0.017)
    s.rod("Iron", (0, y - 0.69, f + 0.87), (0, y - 0.69, 2.38), 0.09, 24)
    s.rod("Iron", (0, y - 0.69, 2.38), (0, y - 0.3, 2.38), 0.09, 24)


def bench(s):
    f = s.floor
    s.select("Studio.Bench", 0.005)
    for i in range(6):
        s.box("Floor", (i - 2.5) * 0.177, 0, f + 0.86, 0.175, 2.51, 0.091)
    for sign in (-1, 1):
        s.box("Oak", sign * 0.43, 0, f + 0.723, 0.079, 2.15, 0.187)
        s.box("Oak", 0, sign * 1.03, f + 0.176, 0.91, 0.074, 0.11)
        for end in (-1, 1):
            s.box("Oak", sign * 0.43, end * 1.03, f + 0.407, 0.097, 0.097, 0.814)
    s.box("Oak", 0, 0, f + 0.176, 0.083, 2.06, 0.086)


def build(design):
    s = Assembly(design)
    for side in SIDES:
        wall(s, side)
    roof(s)
    interior(s)
    return s
