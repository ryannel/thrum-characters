"""Steep red pantile roofs, copper-lined dormers and limewashed stacks."""

from math import cos, sin, pi, hypot
from ...surfaces import MATERIALS
from ..geometry import rectangle


def dormer(s, x, n):
    p = s.plan
    m = "Verdigris" if p.lot["trade"] in ("Bistro", "Baker") else "Lead"
    z = p.height + 0.652
    wall = 0.63
    span = 0.587
    h = 1.278
    v = z + h
    s.select("Dormers")
    # Open, glazed front. The cheeks turn back into the existing roof.
    for sign in (-1, 1):
        a = x + span * sign
        outline = [
            (wall, z - 0.25),
            (wall, v),
            (wall + 2.64, v),
            (wall + 2.64, z - 0.25),
        ]
        with s.along((a + 0.045, 0), (a + 0.045, 1)):
            s.prism(m, outline, 0, 0.094)
    if p.lot["trade"] == "Inn":
        cap = [(x + span, v)] + [(x, v + 0.308), (x - span, v)]
    elif p.lot["trade"] == "Bistro":
        cap = [
            (x + span * cos(k * pi / 10), v + 0.257 * sin(k * pi / 10))
            for k in range(11)
        ]
    else:
        cap = [(x + span, v), (x - span, v)]
    outline = [(x - span, z - 0.163), (x + span, z - 0.163)] + cap
    s.prism(
        m,
        outline,
        wall - 0.048,
        wall + 0.076,
        [rectangle(x - 0.501, x + 0.501, z, v - 0.055)],
    )
    s.panel("Shadow", x - 0.53, x + 0.53, wall + 0.407, z - 0.04, v + 0.04)
    s.panel("Glazing", x - 0.511, x + 0.511, wall + 0.062, z - 0.01, v - 0.03)
    s.block(
        "Zinc", x - 0.655, x + 0.655, wall - 0.13, wall + 0.15, z - 0.088, z + 0.022
    )
    frame = "Ivory" if p.lot["trade"] != "Baker" else "Ink"
    for j in (-1, 0, 1):
        s.box(
            frame,
            x + 0.476 * j,
            wall + 0.009,
            z + (h - 0.051) * 0.5,
            0.052,
            0.09,
            h - 0.035,
        )
    for k in (0.025, 0.47, 0.925):
        s.box(frame, x, wall + 0.006, z + k * h, 0.968, 0.083, 0.05)
    for a, b in zip(cap, cap[1:]):
        s.bar(m, a, b, wall + 1.273, 0.071, 2.828)
        s.bar("Zinc", a, b, wall - 0.121, 0.091, 0.058)


def roof(s):
    p = s.plan
    e, w, d = p.height, p.w, p.depth
    z = e + p.rise
    s.level = "Roof"
    s.select("Rake")
    with s.along((w - 0.002, 0), (w - 0.002, 1)):
        tri = [(0.028, e - 0.021), (d - 0.028, e - 0.021), (d * 0.5, z)]
        for t in (0, w - 0.21):
            s.prism("Stucco", tri, t, t + 0.203)
    MATERIALS["Pantiles"] = ("ffffff", 0.72, 0, None)
    MATERIALS["Verdigris"] = ("386960", 0.56, 0.36, "stone")
    s.select("Clay")
    # Leave an actual hole between each pair of dormer cheeks. A continuous
    # sloping roof would remain visible through the bottom of their glass.
    half = d * 0.5
    with s.along((w, 0), (w, 1)):

        def patch(x0, x1, y0, y1):
            def height(y):
                return e + 0.063 + (y + 0.148) / (half + 0.148) * (p.rise + 0.089)

            if x1 > x0 and y1 > y0:
                s.bar(
                    "Pantiles",
                    (y0, height(y0)),
                    (y1, height(y1)),
                    w - (x1 + x0) * 0.5,
                    0.123,
                    x1 - x0,
                )

        left = 0.0015
        holes = [(u - 0.563, u + 0.563, 0.642, 2.10) for u in p.lot["dormers"]]
        if g := p.lot["gable"]:
            holes.append(
                (
                    g["center"] - g["span"] * 0.5,
                    g["center"] + g["span"] * 0.5,
                    -0.148,
                    0.63,
                )
            )
        for lo, hi, front, back in holes:
            patch(left, lo, -0.148, half)
            patch(lo, hi, -0.148, front)
            patch(lo, hi, back, half)
            left = hi
        patch(left, w - 0.0015, -0.148, half)
        s.bar(
            "Pantiles",
            (d + 0.148, e + 0.063),
            (half, z + 0.152),
            w * 0.5,
            0.123,
            w - 0.003,
        )
    s.select("Ridge")
    s.rod(
        "Russet",
        (0.014, d * 0.5, z + 0.203),
        (w - 0.014, d * 0.5, z + 0.203),
        0.111,
        10,
    )
    count = round(w / 0.446)
    for i in range(count):
        u = (i + 0.5) * w / count
        s.rod(
            "Red",
            (u - 0.015, d * 0.5, z + 0.203),
            (u + 0.015, d * 0.5, z + 0.203),
            0.126,
            9,
        )
    for x in (0.094, w - 0.094):
        for y in (0, d):
            s.rod("Red", (x, y, e + 0.13), (x, d * 0.5, z + 0.184), 0.099, 8)
    if g := p.lot.get("gable"):
        x, h, b = g["center"], g["apex"], g["span"] * 0.5
        s.select("CrossGable")
        s.prism("Stucco", [(x - b, e), (x + b, e), (x, h - 0.092)], 0.317, 1.48)
        for side in (-1, 1):
            s.bar(
                "Pantiles",
                (x + b * side, e + 0.017),
                (x, h + 0.023),
                d * 0.216,
                0.121,
                d * 0.427,
            )
        s.rod("Russet", (x, 0.07, h + 0.096), (x, d * 0.446, h + 0.096), 0.079, 8)
    for i, x in enumerate(p.lot["dormers"]):
        dormer(s, x, i)
    s.select("Flue", 0.005)
    u = 1.09 if p.index % 2 == 0 else w - 1.11
    v = d * 0.5 - 1.17
    for low, high, span, mat in (
        (-1.42, 1.31, 0.77, "Brick"),
        (0.838, 0.968, 0.89, "Limestone"),
        (1.299, 1.418, 0.838, "Limestone"),
        (1.407, 1.536, 0.925, "Limestone"),
    ):
        s.box(mat, u, v, z + (low + high) * 0.5, span, span, high - low)
    s.select("Pots")
    for n in (-1, 1):
        s.turned(
            "Terracotta",
            u + n * 0.192,
            v,
            [
                (z + 1.515, 0.133),
                (z + 1.894, 0.113),
                (z + 1.921, 0.137),
                (z + 1.999, 0.137),
            ],
            9,
        )
        s.rod(
            "Ink",
            (u + n * 0.192, v, z + 1.998),
            (u + n * 0.192, v, z + 2.003),
            0.094,
            9,
        )


def finish(folder, p):
    from .tiles import bind, clay
    import bpy

    if p.canal and p.lot["coat"] == "brick":
        from .tiles import masonry

        masonry(folder, p)
    if p.georgian:
        return
    bind(folder, "Pantiles", "clay", clay)
    mesh = bpy.data.objects[p.id + ".Roof.Clay"].data
    mesh["preserve_uv"] = True
    uv = mesh.uv_layers.active
    for face in mesh.polygons:
        side = face.center.y < p.depth * 0.5
        for i in face.loop_indices:
            x, y, z = mesh.vertices[mesh.loops[i].vertex_index].co
            if p.canal and p.lot["gable"]:
                from .gables import unwrap

                uv.data[i].uv = unwrap(p, face, x, y, z)
            elif abs(face.normal.x) > 0.85:
                uv.data[i].uv = (y / 2.1, z / 2.75)
            else:
                uv.data[i].uv = (
                    x / 2.1,
                    hypot(y if side else p.depth - y, z - p.height) / 2.75,
                )
