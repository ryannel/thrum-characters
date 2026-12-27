"""One opening profile drives the masonry cut, voussoirs, glazing and swinging leaves."""

from math import acos, cos, pi, sin, sqrt

from .section import crown, outline


def arch(s, a, name):
    x, z, r = crown(a)
    circle = a["kind"] == "round"
    start = 0 if circle else acos(min(1, a["width"] / (2 * r)))
    end = 2 * pi if circle else pi - start
    thickness = 0.125 if circle else 0.24
    count = 32 if circle else 19 if a["kind"] == "door" else 17
    s.select(name + ".Arch", 0.002)
    s.band("Mortar", x, z, r, r + thickness, start, end, -0.015, 0.01, count * 2)
    for i in range(count):
        u = start + (end - start) * i / count
        v = start + (end - start) * (i + 1) / count
        key = i == count // 2 and not circle
        gap = 0.005 / r
        m = "Limestone" if key else ("Flame", "Russet", "Red", "Flame", "Red")[i % 5]
        s.band(
            m,
            x,
            z,
            r,
            r + thickness + (0.075 if key else 0),
            u + gap,
            v - gap,
            -0.067 if key else -0.029,
            0.003,
            2,
        )
    if a["kind"] == "window":
        sill, w = a["sill"], a["width"]
        s.box("Limestone", x, 0.115, sill - 0.067, w + 0.25, 0.505, 0.134)
        s.box("Limestone", x, -0.068, sill - 0.15, w + 0.105, 0.121, 0.034)


def window(s, a, name):
    x, z, r = crown(a)
    circle = a["kind"] == "round"
    sill = a["sill"]
    s.select(name + ".Glass")
    points = outline(a)
    s.mesh("Glazing", [(u, 0.17, v) for u, v in points], [tuple(range(len(points)))])
    s.select(name + ".Iron", 0.0018)
    for start in [0, pi] if circle else [0]:
        s.band("Iron", x, z, r - 0.042, r, start, start + pi, 0.108, 0.202)
        s.band(
            "Iron",
            x,
            z,
            r * 0.43 - 0.012,
            r * 0.43 + 0.012,
            start,
            start + pi,
            0.135,
            0.187,
            16,
        )
    for i in range(8 if circle else 1, 16 if circle else 4):
        t = i * pi / 4
        s.bar(
            "Iron",
            (x + 0.43 * r * cos(t), z + 0.43 * r * sin(t)),
            (x + 0.97 * r * cos(t), z + 0.97 * r * sin(t)),
            0.157,
            0.022,
            0.054,
        )
    if circle:
        return
    h = z - sill
    for side in (-1, 1):
        s.box("Iron", x + side * (r - 0.021), 0.155, sill + h / 2, 0.042, 0.094, h)
        s.box("Iron", x + side * 0.43 * r, 0.157, sill + h / 2, 0.023, 0.054, h)
    for i in range(5):
        edge = i in (0, 4)
        s.box(
            "Iron",
            x,
            0.153,
            sill + max(0.021, h * i / 4),
            2 * r - 0.06,
            0.072 if edge else 0.048,
            0.042 if edge else 0.02,
        )


HINGE_Y = 0.065
BACK_Y = 0.157
EDGE_SETBACK = 0.075


def leaf_span(width):
    """Keep the back corner within its half of the doorway over the entire swing.

    The hinge-to-corner radius (not just the face width) must fit, including
    for two leaves moving independently. Reserve 1 mm at the centre plane.
    """
    half = width / 2 - EDGE_SETBACK
    return min(half - 0.005, sqrt((half - 0.001) ** 2 - (BACK_Y - HINGE_Y) ** 2))


def door(s, a, name):
    x, z, r = crown(a)
    half = a["width"] / 2
    floor = a["sill"]
    s.select(name + ".Threshold", 0.006)
    thickness = min(floor, 0.16)
    s.box(
        "Limestone",
        x,
        0.12,
        floor - thickness / 2 + 0.001,
        half * 2 + 0.24,
        0.48,
        thickness + 0.002,
    )
    for i in range(2 if floor > 0.16 else 0):
        s.box(
            "Limestone",
            x,
            -0.27 - i * 0.3,
            floor * (2 - i) / 6,
            half * 2 + 0.46 + i * 0.2,
            0.30,
            floor * (2 - i) / 3,
        )
    s.select(name + ".Jamb", 0.003)
    paint = "Navy" if s.timber else "Paint"
    if s.timber:
        s.box(paint, x, 0.15, floor + a["height"] - 0.035, 2 * half, 0.12, 0.07)
    else:
        s.band(
            paint, x, z, r - 0.07, r, acos(half / r), pi - acos(half / r), 0.086, 0.208
        )
    for sign, label in ((-1, "L"), (1, "R")):
        edge = x + sign * (half - 0.035)
        s.select(name + ".Jamb", 0.003)
        jamb = a["height"] - (0.07 if s.timber else 0.18 * half)
        s.box(paint, edge, 0.15, jamb / 2 + floor, 0.07, 0.12, jamb)
        pivot = (x + sign * (half - EDGE_SETBACK), HINGE_Y, floor)
        span = leaf_span(a["width"])
        gap = half - EDGE_SETBACK - span
        ident = name + ".Leaf" + label
        s.select(ident, 0.002, pivot)
        s.doors[ident] = dict(
            origin=s.part.pivot,
            axis=[0, 0, 1],
            degrees=sign * 90,
            opening=name,
            leaf_width=span,
        )

        def top(u):
            return (
                floor + a["height"] - 0.073
                if s.timber
                else z + sqrt((r - 0.073) ** 2 - u**2)
            )

        for i in range(7):
            u, v = gap + i * span / 7, gap + (i + 1) * span / 7
            s.prism(
                paint if s.timber or i % 3 else "Teal",
                [
                    (x + sign * u, floor + 0.012),
                    (x + sign * v, floor + 0.012),
                    (x + sign * v, top(v)),
                    (x + sign * u, top(u)),
                ],
                0.092,
                BACK_Y,
            )
        for dz in (0.28, a["height"] - 0.75):
            s.box("Iron", pivot[0] - sign * 0.34, 0.082, floor + dz, 0.68, 0.02, 0.067)
            s.box(
                "Oak",
                pivot[0] - sign * span / 2,
                0.181,
                floor + dz,
                span - 0.075,
                0.048,
                0.12,
            )
            s.rod(
                "Iron",
                (pivot[0], HINGE_Y, floor + dz - 0.094),
                (pivot[0], HINGE_Y, floor + dz + 0.094),
                0.017,
            )
            for k in range(4):
                u = pivot[0] - sign * (0.09 + 0.18 * k)
                s.rod("Brass", (u, 0.061, floor + dz), (u, 0.078, floor + dz), 0.013)
        handle = x + sign * 0.115
        s.box("Iron", handle, 0.083, floor + 1.08, 0.067, 0.017, 0.24)
        s.rod(
            "Brass", (handle, 0.011, floor + 1.08), (handle, 0.092, floor + 1.08), 0.022
        )
        s.rod(
            "Brass", (handle, 0.004, floor + 1.08), (handle, 0.038, floor + 1.08), 0.044
        )
