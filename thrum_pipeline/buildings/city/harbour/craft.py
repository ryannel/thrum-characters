"""Moored craft. All parts stay in the shared public-space layer."""

from math import sin


def moorings(width, canal=False):
    if canal:
        n = round(width / 15)
        for j in range(n):
            yield (
                width * (j + 0.53) / n,
                -11.646 - 0.273 * (j % 2),
                5.41 + 0.541 * (j % 3),
                ("Oxide", "Pine", "Navy")[j % 3],
                False,
            )
        return
    if width > 24:
        yield width * 0.211, -12.56, min(width * 0.274, 14.61), "Navy", True
    if width > 31:
        yield width * 0.785, -12.86, min(width * 0.332, 16.79), "Pine", True
    if width > 51:
        yield width * 0.451, -11.349, 5.63, "Oxide", False


def sheer(t):
    return 0.08 * t + 0.221 * t * t


def breadth(t):
    return max(0.002, (1 - t) * (1 + 0.767 * t)) ** 0.685


def rope(s, a, b, sag=0.17, r=0.011, mat="Ink"):
    last = a
    for j in range(1, 9):
        t = j / 8
        x, y, z = [u * (1 - t) + v * t for u, v in zip(a, b, strict=True)]
        nxt = (x, y, z - 4 * t * (1 - t) * sag)
        s.rod(mat, last, nxt, r, 5)
        last = nxt


def cutter(s, length, finish, tall):
    w = length * 0.119 if tall else 0.84
    free = 0.81 if tall else 0.43
    deck = -1.34 + free
    rows = 28
    sections = [-1 + j * 1.987 / rows for j in range(rows + 1)]

    def at(t, sign=1, flare=1.0, h=0.0):
        return t * length * 0.5, w * sign * flare * breadth(t), deck + h + sheer(t)

    heights = [
        (-free - 0.43, 0.49),
        (-free * 0.86, 0.845),
        (-0.231, 0.96),
        (-0.17, 0.975),
        (-0.057, 1.0),
        (0.0, 1.01),
    ]
    for sign in (-1, 1):
        for (h0, m0), (h1, m1), mat in zip(
            heights, heights[1:], ("Russet", finish, "Ivory", finish, "Oak")
        ):
            verts = [
                at(t, sign, m, h) for t in sections for h, m in ((h0, m0), (h1, m1))
            ]
            faces = [(j, j + 2, j + 3, j + 1) for j in range(0, rows * 2, 2)]
            s.mesh(mat, verts, faces if sign < 0 else [f[::-1] for f in faces])
    for i, t in enumerate([sections[0], sections[-1]]):
        verts = [at(t, sign, m, h) for h, m in heights for sign in (-1, 1)]
        faces = [(j, j + 1, j + 3, j + 2) for j in range(0, len(verts) - 2, 2)]
        s.mesh(finish, verts, faces if i else [f[::-1] for f in faces])
    verts = [at(t, sign, 1.01) for t in sections for sign in (-1, 1)]
    s.mesh("Boards", verts, [(j, j + 2, j + 3, j + 1) for j in range(0, rows * 2, 2)])
    for sign in (-1, 1):
        for a, b in zip(sections, sections[1:]):
            s.rod("Oak", at(a, sign), at(b, sign), 0.056 if tall else 0.028, 6)
    if not tall:
        for t in (-0.71, -0.014, 0.51):
            x, r, z = at(t)
            s.box("Mahogany", x, 0, z + 0.032, 0.282, r * 1.85, 0.092)
        for side in (-1, 1):
            s.rod(
                "Oak",
                (-0.94, side * 0.541, deck + 0.099),
                (1.96, side * 0.175, deck + 0.197),
                0.032,
                8,
            )
        return
    for sign in (-1, 1):
        last = None
        for t in sections[::2]:
            a = at(t, sign)
            b = at(t, sign, 1, 0.367)
            s.rod("Brass", a, b, 0.019, 6)
            if last:
                s.rod("Iron", last, b, 0.019, 6)
            last = b
        for t in (-0.58, -0.38, -0.16, 0.19, 0.39):
            x, y, z = at(t, sign, 0.947, -0.452)
            s.rod("Brass", (x, y - 0.053, z), (x, y + 0.053, z), 0.106, 12)
            s.rod("Ink", (x, y - 0.059, z), (x, y + 0.059, z), 0.074, 12)
    # Pilothouse, companionway, smoke vent and line locker.
    x = -length * 0.171
    s.box("Ivory", x, 0, deck + 0.263, length * 0.245, w * 1.366, 0.624)
    s.box("Mahogany", x, 0, deck + 0.795, length * 0.214, w * 1.211, 0.572)
    s.box("Linen", x, 0, deck + 1.123, length * 0.235, w * 1.32, 0.108)
    for sign in (-1, 1):
        for i in range(-2, 3):
            s.box(
                "Marine",
                x + length * 0.0395 * i,
                sign * w * 0.611,
                deck + 0.806,
                length * 0.033,
                0.036,
                0.401,
            )
    for i in range(5):
        s.box(
            "Oak",
            length * 0.288 + (i - 2) * 0.155,
            0,
            deck + 0.113,
            0.129,
            0.907,
            0.244,
        )
    s.rod("Iron", (x - 0.66, 0, deck + 1.106), (x - 0.66, 0, deck + 1.59), 0.111, 9)
    s.rod("Zinc", (x - 0.66, 0, deck + 1.59), (x - 0.66, 0, deck + 1.67), 0.133, 9)
    # The spars and shrouds share the same anchors and vary with the hull length.
    stem = at(0.97, 0)
    bowsprit = (length * 0.649, 0, deck + 0.716)
    s.rod("Oak", at(0.716, 0, 0.53, 0.174), bowsprit, 0.09, 9)
    rope(s, bowsprit, stem, 0.262, 0.015)
    mx = length * 0.093
    tip = (mx - 0.301, 0, deck + 0.843 * length)
    heel = (mx, 0, deck + 0.03)
    s.rod("Oak", heel, tip, 0.11, 10)
    s.rod("Ivory", (tip[0], 0, tip[2] - 0.5), (tip[0], 0, tip[2] + 0.32), 0.072, 9)
    boom = (-length * 0.428, 0.08, deck + 2.35)
    s.rod("Oak", (mx - 0.034, 0, deck + 1.81), boom, 0.079, 10)
    rope(s, boom, tip, 0.323)
    rope(s, bowsprit, tip, 0.176)
    rope(s, at(-1, 0), tip, 0.183)
    for side in (-1, 1):
        for t in (-0.11, 0.02, 0.146):
            rope(s, at(t, side, 0.977), tip, 0.048)
        rope(s, at(-0.63, side), boom, 0.41, 0.014, "Oak")
    for a in (0.595, 0.749):
        u, v = (mx - 0.301 * a, deck + 0.843 * length * a)
        span = 0.099 * length if a < 0.67 else 0.068 * length
        s.rod("Oak", (u, -span, v), (u, span, v), 0.036, 7)
        for side in (-1, 1):
            rope(s, (u, span * side, v), tip, 0.055)
            rope(s, (u, span * side, v), at(-0.073, side), 0.085)
    # Rolled cotton along the boom with ties and a small pennant.
    for j in range(18):

        def pt(k):
            t = 0.035 + 0.958 * k / 18
            return (
                mx * (1 - t) + boom[0] * t,
                0.02,
                deck + 2.0 + 0.54 * t + 0.062 * sin(t * 16.5),
            )

        s.rod("Linen", pt(j), pt(j + 1), 0.115 + 0.031 * sin(j * 1.26), 8)
        if j % 3 == 0:
            s.rod("Oak", pt(j), pt(j + 0.061), 0.152, 9)
    a, _, b = tip
    s.mesh(
        "Oxide" if finish == "Pine" else "Ochre",
        [
            (a, 0, b + 0.31),
            (a - 0.74, 0.14, b + 0.21),
            (a - 1.42, 0.09, b + 0.083),
            (a - 0.73, 0.14, b - 0.035),
            (a, 0, b - 0.103),
        ],
        [(0, 1, 3, 4), (1, 2, 3)],
    )


def moor(s, w, canal=False):
    for i, (x, y, length, colour, tall) in enumerate(moorings(w, canal)):
        s.level = "Moorings"
        s.select(f"Boat{i + 1}")
        with s.along((x, y), (x + 1, y)):
            cutter(s, length, colour, tall)
        for sign in (-1, 1):
            a = (
                x + sign * length * 0.373,
                y + (0.87 if tall else 0.68),
                -0.245 if tall else -0.741,
            )
            b = (x + sign * length * 0.593, -9.506, 0.091)
            rope(s, a, b, 0.194, 0.024, "OldWood")
            s.rod("Zinc", (b[0], b[1], 0), b, 0.076, 8)
