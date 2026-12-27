"""Street-only terrace grammar with fanlights, ashlar, ironwork and slate.

The bay centres and upper sills come from the layout. All details below the
string course and behind the parapet are designed, including door numbers.
"""

from math import ceil, cos, pi, sin

from ...section import arc
from ...surfaces import MATERIALS
from ..geometry import rectangle
from .architecture import bays, reveal
from .canal import stairs, windowbox


def door(s, x, r, base, head):
    p = s.plan
    panel = p.front
    colour = "Ivory"
    a, b = x - r, x + r
    w = r * 2
    s.select("Arch")
    # Segment the raised stone surround. The wall behind has a semicircular void.
    for i in range(13):
        depth = 0.138 if i == 6 else 0.084
        s.band(
            "Limestone",
            x,
            head,
            r - 0.007,
            r + depth + 0.065,
            (i + 0.02) * pi / 13,
            (i + 0.98) * pi / 13,
            -depth,
            0.039,
            4,
        )
    s.band(colour, x, head, r - 0.043, r + 0.021, 0, pi, -0.109, 0.182, 32)
    s.band(colour, x, head, r + 0.033, r + 0.06, 0, pi, -0.137, -0.076, 32)
    s.select("Fanlight")
    fan = arc(x, head, r + 0.001, count=32)
    s.prism("RoomHoney", fan, 0.247, 0.283)
    s.prism("Glazing", fan, 0.118, 0.123)
    s.band(colour, x, head, 0.116, 0.148, 0, pi, 0.056, 0.11, 20)
    s.band(colour, x, head, r * 0.67 - 0.011, r * 0.67 + 0.009, 0, pi, 0.075, 0.113, 28)
    for k in range(1, 10):
        theta = k * pi / 10
        u, t = cos(theta), sin(theta)
        s.bar(
            colour,
            (x + u * 0.14, head + t * 0.14),
            (x + u * (r - 0.028), head + t * (r - 0.028)),
            0.086,
            0.017,
            0.041,
        )
    s.light(x, 0.204, head + 0.21, 9.3, 0.118)
    s.select("Tuscan", 0.003)
    col = r + 0.073
    for side in (-1, 1):
        m = x + side * col
        s.box(colour, m, -0.036, (head + base) * 0.5, 0.205, 0.317, head - base)
        s.box("Bluestone", m, -0.108, base + 0.102, 0.241, 0.386, 0.239)
        s.turned(
            colour,
            m,
            -0.166,
            [
                (base + 0.218, 0.119),
                (base + 0.292, 0.119),
                (base + 0.317, 0.088),
                (base + 0.346, 0.109),
                (base + 0.376, 0.109),
                (base + 0.421, 0.089),
                (head - 0.287, 0.074),
                (head - 0.263, 0.088),
                (head - 0.239, 0.073),
                (head - 0.166, 0.088),
                (head - 0.138, 0.115),
                (head - 0.107, 0.115),
            ],
            14,
        )
        s.box(colour, m, -0.164, head - 0.082, 0.269, 0.291, 0.074)
        s.box(colour, m, -0.161, head - 0.034, 0.304, 0.339, 0.028)
        s.box(
            panel,
            x + side * (r - 0.047),
            0.017,
            (base + head) * 0.5,
            0.083,
            0.176,
            head - base,
        )
    s.box("Limestone", x, 0.014, base - 0.023, w + 0.295, 0.562, 0.076)
    for dz, wide, deep in (
        (-0.11, 0.104, 0.225),
        (-0.052, 0.219, 0.291),
        (0.002, 0.289, 0.347),
    ):
        s.box(colour, x, -0.037, head + dz, w + wide, deep, 0.063)
    # Recessed six-panel door with a brass letterbox and ring knocker.
    s.select("Joinery", 0.003)
    s.block(panel, a, b, 0.091, 0.171, base, head - 0.087)
    for low, high in ((0.068, 0.316), (0.39, 0.714), (0.762, 0.886)):
        h = (high - low) * (head - base)
        for side in (-1, 1):
            u = x + side * w * 0.191
            v = base + (high + low) * 0.5 * (head - base)
            s.box("Shadow", u, 0.079, v, 0.294 * w, 0.038, h)
            s.box(panel, u, 0.047, v, 0.294 * w - 0.033, 0.033, h - 0.044)
            s.box(panel, u, 0.022, v, 0.294 * w - 0.084, 0.026, h - 0.109)
    s.select("Hardware", 0.002)
    y = base + 0.355 * (head - base)
    s.box("Brass", x, 0.038, y, 0.285, 0.115, 0.084)
    s.box("Shadow", x, -0.021, y, 0.239, 0.014, 0.032)
    s.box("Brass", x, -0.029, y + 0.022, 0.251, 0.022, 0.021)
    y = base + 0.601 * (head - base)
    s.rod("Brass", (x, -0.026, y), (x, 0.114, y), 0.043, 10)
    s.band(
        "Brass", x, y - 0.071, 0.061, 0.084, 0.013, pi * 2 - 0.013, -0.039, -0.012, 18
    )
    s.oval("Brass", x, 0.04, base + 0.953, 0.047, 0.067, 0.046, 10)
    s.sign(p.lot["label"], x, 0.078, head - 0.253, 0.353, 0.099, "Brass", "Number")
    stairs(s, x, w + 0.393, base, p.lot["stoop"])


def course(s, x0, x1, z, h, step):
    if x1 - x0 < 0.08:
        return
    n = max(1, round((x1 - x0) / 0.746))
    unit = (x1 - x0) / n
    for i in range(n):
        shift = 0.17 * unit * (step % 2)
        a = x0 + unit * i + (shift if i else 0)
        b = x0 + unit * (i + 1) + (shift if i + 1 < n else 0)
        s.box(
            "StairCap",
            (a + b) * 0.5,
            -0.009,
            z + h * 0.5,
            b - a - 0.009,
            0.048,
            h - 0.012,
        )


def basewall(s, top):
    p = s.plan
    s.level = "F0"
    voids = []
    breaks = []
    windows = []
    for i, x, w, _, _, entrance in bays(p):
        if entrance:
            r = min(0.677, w * 0.42)
            base = 0.163 * p.lot["stoop"]
            head = min(base + 2.304, top - r - 0.267)
            voids.append([(x - r, base), (x + r, base), *arc(x, head, r, count=32)])
            anchor = (x, r, base, head)
            breaks.append((x, r, base, head, r))
            continue
        width = min(p.first[i][2] + 0.086, w - 0.155)
        bottom = max(0.712, top - 3.065)
        h = top - 0.421 - bottom
        windows.append((x, bottom, width, h))
        breaks.append((x, width * 0.5, bottom, top - 0.421, 0.0))
        voids.append(rectangle(x - width * 0.5, x + width * 0.5, bottom, top - 0.421))
    s.select("Plinth")
    s.prism("Bluestone", rectangle(0.004, p.w - 0.004, -0.156, top), 0, 0.316, voids)
    s.select("Ashlar", 0.003)
    n = round(top / 0.31)
    h = top / n
    for i in range(n):
        z = i * h
        a = 0.004
        for x, t, b, head, r in breaks:
            if z + h < b - 0.031 or z > head + r + 0.066:
                continue
            u = t + 0.019
            if r and z > head:
                u = max(0, (r + 0.052) ** 2 - (z - head) ** 2) ** 0.5
            course(s, a, x - u, z, h, i)
            a = x + u
        course(s, a, p.w - 0.004, z, h, i)
    for j, box in enumerate(windows):
        reveal(s, box, j + 3, register=False)
        x, z, w, h = box
        s.select("Basement")
        s.box("Bluestone", x, -0.041, z - 0.158, w + 0.238, 0.158, 0.15)
        s.box("Ink", x, -0.054, (z - 0.213) * 0.51, w, 0.105, z - 0.258)
        for k in range(10):
            u = x + w * (k - 4.5) / 10
            s.rod("Iron", (u, -0.117, 0.06), (u, -0.117, z - 0.19), 0.015, 6)
    door(s, *anchor)
    return anchor


def iron(s, a, b, y, z, h, pointed=False):
    """Spear-head fence or balcony with a ring frieze. All elements have depth."""
    if b - a < 0.125:
        return
    n = max(1, ceil((b - a) / 0.162))
    step = (b - a) / n
    s.select("Balcony" if not pointed else "StreetFence")
    for low, thick in ((0.09, 0.031), (h - 0.174, 0.024), (h, 0.041)):
        s.box("Iron", 0.5 * (a + b), y, z + low, b - a + 0.048, 0.052, thick)
    for i in range(n + 1):
        x = a + i * step
        post = i in (0, n) or i % 9 == 0
        r = 0.026 if post else 0.013
        s.rod("Iron", (x, y, z - 0.012), (x, y, z + h + 0.013), r, 6)
        if post:
            s.rod("Iron", (x, y, z + h - 0.059), (x, y, z + h + 0.028), 0.036, 7)
            s.oval("Iron", x, y, z + h + 0.053, 0.039, 0.039, 0.05, 7)
        if pointed:
            t = z + h + (0.095 if post else 0.008)
            s.turned(
                "Iron",
                x,
                y,
                [
                    (t, 0.016),
                    (t + 0.026, 0.016),
                    (t + 0.049, 0.032),
                    (t + 0.136, 0.002),
                ],
                5,
            )
        elif i < n:
            s.band(
                "Iron",
                x + step * 0.5,
                z + h - 0.087,
                0.30 * step,
                0.43 * step,
                0.021,
                2 * pi - 0.021,
                y - 0.012,
                y + 0.012,
                10,
            )
            if i % 2 == 0:
                s.oval("Iron", x, y, z + 0.38 * h, 0.027, 0.026, 0.067, 6)


def strings(s, z):
    p = s.plan
    s.select("String")
    for h, t, d, mat in (
        (-0.147, 0.131, 0.15, "StairCap"),
        (-0.061, 0.048, 0.231, "Ivory"),
        (-0.019, 0.044, 0.276, "Lead"),
    ):
        s.box(mat, p.w * 0.5, -d * 0.5 + 0.018, z + h, p.w - 0.007, d, t)


def joints(s, rows, base):
    """Dress the stone upper wall, interrupting each bed joint at the openings."""
    p = s.plan
    s.select("StoneCourses")
    MATERIALS["Recess"] = ("655e51", 0.82, 0, "stone")
    n = ceil((p.height - base) / 0.351)
    for i in range(1, n):
        z = base + (p.height - base) * i / n
        left = 0.003
        for row in rows:
            for x, b, w, h in row:
                if not b - 0.015 < z < b + h + 0.019:
                    continue
                span = x - w * 0.5 - left
                if span > 0.02:
                    s.box("Recess", left + span * 0.5, 0.001, z, span, 0.008, 0.012)
                left = x + w * 0.5
        span = p.w - 0.003 - left
        if span > 0.02:
            s.box("Recess", left + span * 0.5, 0.001, z, span, 0.008, 0.012)


def frontage(s):
    p = s.plan
    rows = p.lot["floors"]
    top = min(4.62, min(b[1] for b in rows[0]) - 0.211)
    x, r, base, _ = basewall(s, top)
    step_length = 0.833 + 0.236 * (p.lot["stoop"] - 1)
    for a, b in ((0.052, x - r - 0.276), (x + r + 0.276, p.w - 0.052)):
        if b - a > 0.231:
            s.select("Seat")
            s.box(
                "Bluestone",
                (a + b) * 0.5,
                -step_length,
                0.107,
                b - a + 0.059,
                0.148,
                0.218,
            )
            s.box(
                "StairCap",
                (a + b) * 0.5,
                -step_length,
                0.194,
                b - a + 0.069,
                0.199,
                0.063,
            )
            iron(s, a, b, -step_length, 0.22, 1.0, True)
    voids = [
        rectangle(x - 0.5 * w, x + 0.5 * w, z, z + h)
        for row in rows
        for x, z, w, h in row
    ]
    s.level = "F1"
    s.select("Facade")
    s.prism(p.wall, rectangle(0.003, p.w - 0.003, top, p.height), 0, 0.316, voids)
    strings(s, top)
    if p.lot["coat"] == "plaster":
        joints(s, rows, top)
    for i, row in enumerate(rows):
        s.level = "F" + str(i + 1)
        if i == 0:
            floor = min(v[1] for v in row) - 0.102
            s.select("BalconySeat")
            s.box(
                "StairCap", p.w * 0.5, -0.294, floor - 0.083, p.w - 0.044, 0.682, 0.14
            )
            s.box(
                "Bluestone", p.w * 0.5, -0.287, floor - 0.171, p.w - 0.046, 0.62, 0.047
            )
            iron(s, 0.078, p.w - 0.078, -0.54, floor, 0.805)
            for x in (0.081, p.w - 0.081):
                with s.along((x, 0), (x, 1)):
                    iron(s, -0.54, -0.055, 0, floor, 0.805)
        for j, box in enumerate(row):
            reveal(s, box, 5 * i + j)
            x, z, w, h = box
            s.select("UpperSashes")
            for side in (-1, 1):
                u = x + side * w / 6
                s.box(p.lot["frame"], u, 0.105, z + 0.5 * h, 0.018, 0.048, h - 0.071)
            if p.lot["coat"] == "brick":
                s.select("Lozenge")
                n = max(7, round(w / 0.109))
                dx = (w + 0.123) / n
                for m in range(n):
                    u = x + (m - 0.5 * (n - 1)) * dx
                    v = 0.203 if m == n // 2 else 0.157
                    s.box(
                        "BrickRed",
                        u,
                        -0.01,
                        z + h + v * 0.5 + 0.006,
                        dx - 0.009,
                        0.048,
                        v,
                    )
            else:
                s.select("Architrave")
                s.box("StairCap", x, -0.014, z + h + 0.078, w + 0.206, 0.158, 0.15)
                for side in (-1, 1):
                    s.box(
                        "StairCap",
                        x + side * (w * 0.5 + 0.041),
                        0.004,
                        z + 0.5 * h,
                        0.083,
                        0.162,
                        h + 0.011,
                    )
            if (i < 2 and p.lot["flowers"] == "row") or (
                i == 0 and j == 0 and p.lot["flowers"] == "single"
            ):
                windowbox(s, x, z, w, p.index * 39 + j)
    s.level = "House"
    strings(s, p.height - 0.073)
    s.select("Dentils")
    n = max(7, int(p.w / 0.196))
    for k in range(n):
        s.box(
            "StairCap",
            (k + 0.5) * p.w / n,
            -0.104,
            p.height - 0.251,
            0.085,
            0.202,
            0.093,
        )
    s.box("Limestone", p.w * 0.5, -0.067, p.height + 0.052, p.w - 0.005, 0.272, 0.211)
    s.box("Lead", p.w * 0.5, -0.072, p.height + 0.162, p.w - 0.005, 0.376, 0.052)
    s.select("Waste")
    x = 0.067
    s.rod("Iron", (x, -0.109, 0.112), (x, -0.109, p.height - 0.148), 0.038, 9)
    for i in range(1, round(p.height / 1.76)):
        z = i * 1.76
        s.rod("Iron", (x, -0.109, z), (x, -0.109, z + 0.066), 0.051, 8)
        s.box("Iron", x, -0.044, z + 0.03, 0.073, 0.132, 0.065)


def chimneys(p):
    for side in (-1, 1):
        yield (
            0.334 if side < 0 else p.w - 0.334,
            p.depth * (0.328 if side < 0 else 0.662),
        )


def roof(s):
    p = s.plan
    e, w, d = p.height, p.w, p.depth
    z = e + p.rise
    s.level = "Roof"
    s.select("Slate")
    with s.along((w, 0), (w, 1)):
        tri = [(0.026, e - 0.066), (d - 0.026, e - 0.066), (d * 0.5, z)]
        for t in (0.004, w - 0.216):
            s.prism(p.wall, tri, t, t + 0.212)
        for start in (0.026, d - 0.026):
            s.bar(
                "Slate",
                (start, e - 0.016),
                (d * 0.5, z + 0.022),
                w * 0.5,
                0.135,
                w - 0.006,
            )
            for x in (0.107, w - 0.107):
                s.bar(p.wall, (start, e + 0.086), (d * 0.5, z + 0.186), x, 0.299, 0.209)
                s.bar(
                    "StairCap",
                    (start, e + 0.256),
                    (d * 0.5, z + 0.356),
                    x,
                    0.066,
                    0.213,
                )
    s.box("Lead", w * 0.5, d * 0.5, z + 0.121, w - 0.006, 0.289, 0.099)
    s.select("Flue")
    for x, y in chimneys(p):
        s.box(p.wall, x, y, e + p.rise * 0.5 + 0.416, 0.582, 1.971, p.rise + 1.054)
        for dz, width, depth, mat in (
            (0.704, 0.623, 2.033, "BrickRed"),
            (0.802, 0.643, 2.107, "BrickRed"),
            (0.948, 0.649, 2.112, "StairCap"),
        ):
            s.box(mat, x, y, z + dz, width, depth, 0.113)
        for j in range(5):
            v = y + 0.369 * (j - 2)
            s.turned(
                "Terracotta",
                x,
                v,
                [
                    (z + 0.968, 0.162),
                    (z + 1.096, 0.162),
                    (z + 1.151, 0.133),
                    (z + 1.599, 0.116),
                    (z + 1.617, 0.149),
                    (z + 1.697, 0.147),
                ],
                10,
            )
            s.rod("Ink", (x, v, z + 1.696), (x, v, z + 1.701), 0.101, 10)


def distant(atlas, p, tiles):
    x, y = p.offset, p.offset + p.w
    d, e = p.depth, p.height
    z = e + p.rise + 0.123
    c = tuple(bytes.fromhex(p.lot["wall"]))
    for s in (0, d):
        points = [(x, s, e), (y, s, e), (y, d * 0.5, z), (x, d * 0.5, z)]
        atlas.face(points if not s else points[::-1], (74, 70, 69), tiles)
    atlas.face([(x, 0, e), (x, d * 0.5, z), (x, d, e)], c)
    atlas.face([(y, d, e), (y, d * 0.5, z), (y, 0, e)], c)
    for dx, v in chimneys(p):
        u = x + dx
        atlas.walls(u - 0.318, u + 0.318, v - 1, v + 1, e, z + 0.913, c)
        for j in range(-2, 3):
            t = v + j * 0.369
            atlas.walls(
                u - 0.137,
                u + 0.137,
                t - 0.137,
                t + 0.137,
                z + 0.913,
                z + 1.563,
                (165, 104, 75),
            )
