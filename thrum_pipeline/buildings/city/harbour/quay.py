"""Public furniture outside the address assets. Local Y is zero at the wall."""

from math import sin, cos, pi, tau
from random import Random
from ...surfaces import MATERIALS
from ..pavement import cycle, hoop
from ..streetscape import lamp


def umbrellas(widths):
    rng = Random(275)
    start = 0.0
    for i, w in enumerate(widths):
        if i % 7 not in (2, 6) and w > 4.1:
            count = 2 if w >= 8.17 else 1
            r = min(1.979, (w / count - 0.25) * 0.5)
            for k in range(count):
                x = start + w * (k + 0.5) / count
                yield (
                    x,
                    -4.24 + rng.uniform(-0.17, 0.17),
                    r,
                    "Paper" if i % 4 != 3 else "Linen",
                )
        start += w


def seat(s, x, y, t, hue):
    u, v = x + 0.735 * cos(t), y + 0.735 * sin(t)
    with s.along((u, v), (u + sin(t), v - cos(t))):
        for side in (-1, 1):
            s.rod(
                "Iron",
                (0.194 * side, 0.226, 0.02),
                (0.194 * side, -0.16, 0.464),
                0.014,
                6,
            )
            s.rod(
                "Iron",
                (0.194 * side, -0.23, 0.02),
                (0.194 * side, 0.17, 0.44),
                0.014,
                6,
            )
            s.rod(
                "Iron",
                (0.194 * side, 0.17, 0.43),
                (0.194 * side, 0.263, 0.842),
                0.014,
                6,
            )
        for k in range(5):
            s.box(hue, 0, (k - 2) * 0.084, 0.461, 0.421, 0.074, 0.026)
        for k in range(2):
            s.box(hue, 0, 0.244 + k * 0.02, 0.698 + k * 0.093, 0.426, 0.022, 0.069)


def parasol(s, x, y, r, tint):
    s.select("Canvas")
    s.turned("Oak", x, y, [(0, 0.04), (2.87, 0.04), (2.903, 0.024)], 8)
    s.turned(
        "Brass", x, y, [(2.82, 0.042), (2.86, 0.078), (2.91, 0.068), (2.951, 0.018)], 8
    )
    s.turned("Floor", x, y, [(0.734, 0.488), (0.778, 0.488), (0.785, 0.48)], 18)
    s.turned(
        "Iron", x, y, [(0, 0.244), (0.038, 0.244), (0.082, 0.083), (0.761, 0.064)], 10
    )
    count = 10
    for i in range(count):

        def canopy(k, u):
            a = tau * (i + k) / count
            reach = r * u * (1 - 0.023 * sin(pi * k))
            return (
                x + reach * cos(a),
                y + reach * sin(a),
                2.85 - u * 0.566 - 0.064 * sin(pi * k) * u,
            )

        s.rod("Oak", canopy(0, 0), canopy(0, 0.993), 0.013, 5)
        s.rod("Oak", (x, y, 1.947), canopy(0, 0.54), 0.012, 5)
        for j in range(3):
            a, b = j / 3, (j + 1) / 3
            f, g = canopy(a, 1), canopy(b, 1)

            def lower(t):
                return t[0], t[1], t[2] - 0.126

            s.mesh(
                tint,
                [canopy(a, 0), f, g, lower(f), lower(g)],
                [(0, 1, 2), (2, 1, 3, 4)],
            )
    s.light(x, y - 0.13, 2.073, 17.0, 0.147)
    s.select("Tables")
    for j in range(3):
        t = tau * j / 3 + x
        seat(s, x, y, t, "Boards" if int(x) % 2 else "Pine")
        u, v = x + 0.34 * cos(t), y + 0.34 * sin(t)
        s.turned("Ivory", u, v, [(0.788, 0.095), (0.798, 0.095), (0.8, 0.079)], 9)
        s.turned("Tile", u, v, [(0.8, 0.038), (0.883, 0.046)], 8)
        s.rod("Mahogany", (u, v, 0.882), (u, v, 0.887), 0.039, 8)


def basket(s, x, y, seed):
    rng = Random(seed)
    s.select("Baskets")
    s.turned(
        "Terracotta",
        x,
        y,
        [(0, 0.217), (0.45, 0.314), (0.48, 0.346), (0.556, 0.346)],
        10,
    )
    s.rod("Shadow", (x, y, 0.552), (x, y, 0.56), 0.285, 10)
    for k in range(38):
        t = rng.uniform(0, tau)
        reach = rng.uniform(0.122, 0.474)
        h = rng.uniform(0.66, 1.05)
        top = (x + reach * cos(t), y + reach * sin(t), h)
        stem = (x + 0.12 * cos(t), y + 0.12 * sin(t), 0.542)
        side = 0.093 * rng.uniform(0.55, 1.24)
        verts = [
            stem,
            (
                x + reach * 0.67 * cos(t) - side * sin(t),
                y + reach * 0.67 * sin(t) + side * cos(t),
                h - 0.058,
            ),
            top,
            (
                x + reach * 0.67 * cos(t) + side * sin(t),
                y + reach * 0.67 * sin(t) - side * cos(t),
                h - 0.058,
            ),
            (x + reach * 0.67 * cos(t), y + reach * 0.67 * sin(t), h - 0.109),
        ]
        s.mesh(
            rng.choice(["Forest", "Olive", "Leaf", "Plants"]),
            verts,
            [(4, i, (i + 1) % 4) for i in range(4)],
        )
        if k % 4 == 0:
            s.rod("Forest", stem, top, 0.009, 5)
            s.oval(rng.choice(["Claret", "Ivory", "Red"]), *top, 0.063, 0.071, 0.061, 6)


def harbourwall(s, w):
    s.level = "Wharf"
    s.select("Setts")
    s.block("Granite", 0, w, -9.6, 0, -1.95, -0.002)
    s.select("Coping")
    count = max(1, round(w / 0.93))
    for j in range(count):
        s.block(
            "Paving",
            j * w / count + 0.004,
            (j + 1) * w / count - 0.004,
            -9.729,
            -9.28,
            -0.152,
            0.008,
        )
    for k in range(5):
        h = -0.288 - 0.268 * k
        s.box("OldWood", w * 0.5, -9.67, h, w, 0.196, 0.261)
    s.box("Tide", w * 0.5, -9.693, -1.65, w, 0.228, 0.35)
    n = round(w / 1.26)
    for j in range(n):
        x = w * (j + 0.5) / n
        s.box("OldWood", x, -9.801, -0.987, 0.18, 0.233, 1.807)
        s.box("Tide", x, -9.803, -1.53, 0.184, 0.236, 0.633)
        for k in (-0.241, -0.792):
            s.rod("Iron", (x, -9.909, k), (x, -9.951, k), 0.034, 7)
    s.box("OldWood", w * 0.5, -9.943, -0.386, w, 0.158, 0.18)
    s.select("Bitts")
    for j in range(round(w / 4.2)):
        x = (j + 0.5) * w / round(w / 4.2)
        s.turned(
            "Iron",
            x,
            -9.238,
            [
                (0, 0.164),
                (0.058, 0.17),
                (0.088, 0.098),
                (0.251, 0.095),
                (0.265, 0.152),
                (0.322, 0.135),
            ],
            10,
        )
        s.rod("Zinc", (x - 0.197, -9.238, 0.247), (x + 0.197, -9.238, 0.247), 0.038, 8)
    s.select("Ladders")
    for j in range(round(w / 17.7)):
        x = w * (j + 0.39) / round(w / 17.7)
        for side in (-0.29, 0.29):
            s.box("Oxide", x + side, -10.145, -0.661, 0.061, 0.084, 2.053)
            s.box("Oxide", x + side, -9.78, 0.385, 0.062, 0.76, 0.072)
            s.box("Oxide", x + side, -9.432, 0.213, 0.062, 0.068, 0.36)
        for k in range(7):
            s.rod(
                "Oxide",
                (x - 0.292, -10.137, 0.162 - k * 0.261),
                (x + 0.292, -10.137, 0.162 - k * 0.261),
                0.029,
                8,
            )


def plantings(w):
    count = round(w / 15)
    for i in range(count):
        x = w * (i + 0.33) / count
        yield 2731 + i * 51, x, -7.11, 7.63 + (i * 3 % 5) * 0.49


def tree_line(s, w):
    from ..canopy import crown

    MATERIALS["Plant.Leaves"] = ("ffffff", 0.86, 0, None)
    MATERIALS["Plant.Bark"] = ("645143", 0.89, 0, "wood")
    result = []
    for j, (seed, x, y, height) in enumerate(plantings(w)):
        result.append(crown(s, seed, x, y, height, j + 1))
        s.select("Guards")
        s.box("Ink", x, y, 0.011, 1.33, 0.922, 0.018)
        for u in (-1, 1):
            s.box("Iron", x, y + u * 0.449, 0.021, 1.394, 0.067, 0.039)
            s.box("Iron", x + u * 0.677, y, 0.021, 0.076, 0.958, 0.041)
            s.rod(
                "Iron", (x + u * 0.518, y, 0.016), (x + u * 0.518, y, 0.856), 0.028, 7
            )
        for i in range(-9, 10):
            if abs(i) > 3:
                s.box("Iron", x + 0.069 * i, y, 0.023, 0.032, 0.889, 0.022)
        for z in (0.411, 0.809):
            for i in range(12):
                a, b = i * pi / 6, (i + 1) * pi / 6
                s.rod(
                    "Iron",
                    (x + 0.521 * cos(a), y + 0.521 * sin(a), z),
                    (x + 0.521 * cos(b), y + 0.521 * sin(b), z),
                    0.023,
                    6,
                )
        basket(s, x + 1.489, y - 0.237, j + 3115)
        if j % 2 == 0:
            with s.along((x - 2.207, y - 0.963), (x - 3.207, y - 0.963)):
                cycle(s, 0, 0, "Paint", 1)
                hoop(s, 0, 0.165)
    return result


def foreshore(s, w):
    MATERIALS.update(
        Granite=("ffffff", 0.84, 0, None),
        Sea=("ffffff", 0.146, 0.53, None),
        OldWood=("81694c", 0.86, 0, "wood"),
        Tide=("474434", 0.93, 0, "wood"),
    )
    harbourwall(s, w)
    widths = s.plan.lot["quay"]
    s.level = "Walk"
    canal = s.plan.lot.get("canal", False)
    trees = tree_line(s, w) if canal else []
    for idx, (x, y, r, t) in enumerate([] if canal else umbrellas(widths)):
        parasol(s, x, y, r, t)
        if idx % 2 == 0:
            basket(s, x - 0.69 * r, y + 0.656 * r, idx + 215)
    for i in range(round(w / 12.6)):
        x = w * (i + 0.58) / round(w / 12.6)
        lamp(s, x, -8.591)
        s.light(x, -8.591, 3.717, 132.0, 0.24)
        if i % 3 != 1:
            hoop(s, x + 1.452, -8.4)
            cycle(
                s, x + 1.452, -8.54, "Navy" if i % 2 else "Claret", 1 if i % 2 else -1
            )
    if round(w / 12.6) > 0:
        MATERIALS["LanternScreen"] = ("f4e3bf", 0.45, 0, None)
        part = s.parts[s.plan.id + ".Walk.Lanterns"]
        part.materials = [
            "LanternScreen" if m == "Paper" else m for m in part.materials
        ]
    s.level = "Water"
    s.select("Surface")
    s.mesh(
        "Sea",
        [(0, -36, -1.34), (w, -36, -1.34), (w, -9.531, -1.34), (0, -9.531, -1.34)],
        [(0, 1, 2, 3)],
    )
    from .craft import moor

    moor(s, w, canal)
    return trees


def finish(folder, p):
    from .tiles import bind, ripples, paving
    import bpy

    bind(folder, "Sea", "ripples", ripples)
    bind(folder, "Granite", "quay", paving)
    for key, scale in [("Water.Surface", 12.0), ("Wharf.Setts", 2.5)]:
        mesh = bpy.data.objects[p.id + "." + key].data
        mesh["preserve_uv"] = True
        uv = mesh.uv_layers.active
        for face in mesh.polygons:
            for i in face.loop_indices:
                a, b, c = mesh.vertices[mesh.loops[i].vertex_index].co
                u, v = (
                    (a, b)
                    if abs(face.normal.z) > 0.5
                    else (a if abs(face.normal.y) > 0.5 else b, c)
                )
                uv.data[i].uv = (u / scale, v / scale)
