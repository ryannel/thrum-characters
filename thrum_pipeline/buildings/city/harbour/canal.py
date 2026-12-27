"""Canal houses with irregular tiers, raised entrances and independent masonry details."""

from math import sin, cos, pi, tau
from random import Random

from .gables import outline, ornament, pitched
from .architecture import bays, reveal
from ..geometry import rectangle
from ...surfaces import MATERIALS


def stairs(s, x, width, rise, count):
    s.select("Stoop", 0.005)
    h = rise / count
    go = 0.236
    landing = 0.833
    run = landing + go * (count - 1)
    for i in range(count):
        z = (i + 1) * h
        start = -run + i * go
        end = start + go if i < count - 1 else 0.126
        s.block("Bluestone", x - width / 2, x + width / 2, start, end, 0, z - 0.033)
        s.block(
            "StairCap",
            x - width / 2 - 0.019,
            x + width / 2 + 0.019,
            start - 0.026,
            end,
            z - 0.038,
            z,
        )
    s.select("Balustrade")
    for side in (-1, 1):
        u = x + side * (width * 0.5 - 0.024)
        for i in range(count + 1):
            bottom = (min(i, count - 1) + 1) * h
            y = -run + i * go + 0.104 if i < count else -0.085
            thick = i in (0, count - 1, count)
            radius = 0.027 if thick else 0.017
            s.rod("Iron", (u, y, bottom - 0.002), (u, y, bottom + 0.848), radius, 7)
            if thick:
                s.turned(
                    "Iron",
                    u,
                    y,
                    [
                        (bottom, 0.068),
                        (bottom + 0.054, 0.066),
                        (bottom + 0.077, 0.038),
                        (bottom + 0.181, 0.024),
                    ],
                    8,
                )
                s.rod("Iron", (u, y, bottom + 0.779), (u, y, bottom + 0.883), 0.044, 8)
                s.oval("Brass", u, y, bottom + 0.902, 0.041, 0.041, 0.063, 7)
            else:
                s.oval("Iron", u, y, bottom + 0.394, 0.032, 0.032, 0.084, 6)
        for dz, r in ((0.189, 0.016), (0.837, 0.027)):
            a = (u, -run + 0.104, h + dz)
            b = (u, -landing + 0.104, rise + dz)
            if count > 1:
                s.rod("Iron", a, b, r, 8)
            s.rod("Iron", b, (u, -0.066, rise + dz), r, 8)
        if count > 2:
            with s.along((u, 0), (u, 1)):
                s.band(
                    "Iron",
                    -run + 0.108,
                    h + 0.733,
                    0.072,
                    0.113,
                    pi * 0.42,
                    pi * 1.99,
                    -0.021,
                    0.021,
                    15,
                )


def entry(s, x, w, rise, head):
    p = s.plan
    panel = p.front
    a, b = x - w * 0.5, x + w * 0.5
    crown = min(rise + 2.446, head - 0.275)
    s.select("Doorcase", 0.004)
    s.block("Ink", a - 0.032, b + 0.032, 0.209, 0.255, rise - 0.038, head + 0.022)
    s.block(panel, a, b, 0.079, 0.161, rise, crown)
    s.block(
        "Limestone", a - 0.043, b + 0.043, -0.119, 0.228, rise - 0.075, rise + 0.016
    )
    for side in (-1, 1):
        u = x + side * (w * 0.5 + 0.022)
        s.box("Limestone", u, 0.047, (head + rise) * 0.5, 0.146, 0.299, head - rise)
        s.box("Ivory", u, -0.112, (head + rise) * 0.5, 0.067, 0.068, head - rise)
        s.box(
            panel,
            u - side * 0.108,
            0.028,
            (head + rise) * 0.5,
            0.063,
            0.151,
            head - rise,
        )
        for v in (rise + 0.122, head - 0.166):
            s.box("Ivory", u, -0.036, v, 0.198, 0.257, 0.244)
    for dz, wide, deep in (
        (0, 0.19, 0.252),
        (0.087, 0.245, 0.31),
        (0.152, 0.338, 0.396),
    ):
        s.box("Ivory", x, -0.037, head + dz, w + wide, deep, 0.09)
    s.box(panel, x, 0.006, crown, w - 0.065, 0.166, 0.11)
    s.panel("Glazing", a + 0.039, b - 0.039, 0.082, crown, head)
    s.panel("RoomHoney", a, b, 0.192, crown, head)
    for i in range(1, 6):
        s.box(
            panel,
            a + w * i / 6,
            0.014,
            (head + crown) * 0.5,
            0.025,
            0.048,
            head - crown,
        )
    if head - crown > 0.84:
        for i in range(1, 1 + int((head - crown) // 0.677)):
            s.box(
                panel,
                x,
                0.024,
                crown + (head - crown) * i / (1 + int((head - crown) // 0.677)),
                w - 0.11,
                0.072,
                0.054,
            )
    for side in (-1, 1):
        for low, high in ((0.084, 0.302), (0.355, 0.57), (0.608, 0.915)):
            u = x + side * w * 0.191
            z = rise + (crown - rise) * (low + high) * 0.5
            hh = (crown - rise) * (high - low)
            s.box("Ink", u, 0.072, z, w * 0.324, 0.042, hh)
            s.box(panel, u, 0.035, z, w * 0.324 - 0.053, 0.039, hh - 0.059)
            s.box(panel, u, 0.018, z, w * 0.324 - 0.095, 0.029, hh - 0.124)
    s.box("Brass", x, -0.027, rise + 0.699, w * 0.275, 0.034, 0.079)
    s.box("Display", x, -0.049, rise + 0.699, w * 0.232, 0.018, 0.036)
    s.rod(
        "Brass",
        (x + w * 0.31, 0.065, rise + 1.064),
        (x + w * 0.31, -0.069, rise + 1.064),
        0.019,
        7,
    )
    s.oval("Brass", x + w * 0.31, -0.081, rise + 1.064, 0.043, 0.045, 0.045, 8)
    s.box(panel, x, -0.104, head + 0.024, 0.397, 0.106, 0.166)
    number = 2 + 2 * (p.index % 94)
    s.sign(str(number), x, -0.162, head + 0.024, 0.337, 0.11, "Gold", "Number")
    stairs(s, x, w + 0.073, rise, p.lot["stoop"])
    s.select("WallLamp")
    t = head + 0.34
    s.box("Iron", x, -0.068, t + 0.056, 0.142, 0.16, 0.228)
    s.rod("Iron", (x, -0.051, t + 0.102), (x, -0.479, t + 0.102), 0.023, 7)
    s.rod("Iron", (x, -0.476, t + 0.119), (x, -0.476, t - 0.056), 0.018, 7)
    s.turned("Light", x, -0.476, [(t - 0.281, 0.082), (t - 0.06, 0.127)], 6)
    s.turned("Iron", x, -0.476, [(t - 0.066, 0.155), (t + 0.026, 0.036)], 6)
    s.turned("Iron", x, -0.476, [(t - 0.332, 0.041), (t - 0.28, 0.109)], 6)
    for i in range(6):
        u, v = cos(i * pi / 3), sin(i * pi / 3)
        s.rod(
            "Iron",
            (x + u * 0.082, -0.476 + v * 0.082, t - 0.28),
            (x + u * 0.126, -0.476 + v * 0.126, t - 0.058),
            0.009,
            5,
        )
    s.light(x, -0.48, t - 0.199, 27, 0.119)


def spring(p):
    # A high first sash implies a taller entrance with a divided fanlight.
    return round(max(3.55, min(6.6, min(a[1] for a in p.first) - 0.82)), 3)


def ground(s):
    p = s.plan
    s.level = "F0"
    course = spring(p)
    rise = 0.165 * p.lot["stoop"]
    head = course - 0.473
    anchors = []
    for i, x, w, _, _, door in bays(p):
        width = min(w - 0.068, 1.262 if door else max(p.first[i][2], 0.879))
        base = rise if door else max(rise + 0.396, head - 3.08)
        anchors.append((x, base, width, head - base, door))
    cuts = [rectangle(u - w / 2, u + w / 2, b, b + h) for u, b, w, h, _ in anchors]
    for u, b, w, h, door in anchors:
        if not door and b > 1.91:
            cuts.append(rectangle(u - w * 0.446, u + w * 0.446, 0.38, b - 0.35))
    s.select("Base")
    outer = "Limestone" if p.index % 4 == 0 else p.wall
    s.prism(outer, rectangle(0.003, p.w - 0.003, -0.155, course), 0, 0.316, cuts)
    s.select("Foundation")
    s.box("Bluestone", p.w * 0.5, -0.038, 0.023, p.w - 0.01, 0.128, 0.241)
    s.box("StairCap", p.w * 0.5, -0.047, 0.139, p.w - 0.01, 0.153, 0.048)
    for j, (u, b, w, h, door) in enumerate(anchors):
        if door:
            entry(s, u, w, b, b + h)
            continue
        reveal(s, (u, b, w, h), j + 3, register=False)
        if b > 1.91:
            reveal(s, (u, 0.38, w * 0.892, b - 0.73), j + 4, register=False)
            s.select("Grille")
            for k in range(-3, 4):
                s.box(
                    "Iron",
                    u + k * w * 0.112,
                    -0.17,
                    (b + 0.03) * 0.5,
                    0.022,
                    0.033,
                    b - 0.637,
                )
            s.box("Lead", u, -0.172, max(0.55, b - 0.549), w + 0.025, 0.039, 0.037)
        elif b > 0.904:
            s.select("Cellar")
            z = (b - 0.165) * 0.47 + 0.147
            height = b - 0.483
            s.box("Bluestone", u, -0.042, z, w + 0.218, 0.137, height + 0.139)
            s.box("Shadow", u, -0.118, z, w, 0.032, height)
            for k in range(1, 8):
                s.box(
                    "Iron", u + w * (k - 4) / 8, -0.143, z, 0.024, 0.044, height + 0.066
                )
            s.box("Lead", u, -0.169, z, w + 0.046, 0.039, 0.037)
    if p.index % 4 in (0, 1):
        s.select("String")
        for dz, h, d, m in [
            (-0.185, 0.18, 0.089, "Limestone"),
            (-0.055, 0.084, 0.144, "Ivory"),
            (0.017, 0.041, 0.167, "Lead"),
        ]:
            s.box(m, p.w / 2, -0.032, course + dz, p.w - 0.008, d, h)


def windowbox(s, x, z, w, key):
    s.select("Flowers")
    rng = Random(key)
    s.box("Iron", x, -0.217, z - 0.187, w + 0.091, 0.312, 0.202)
    s.box("Pine", x, -0.219, z - 0.072, w + 0.122, 0.352, 0.062)
    s.box("Display", x, -0.195, z - 0.038, w + 0.072, 0.274, 0.021)
    for k in range(2):
        u = x + w * (k - 0.5) * 0.81
        s.rod("Iron", (u, -0.038, z - 0.455), (u, -0.357, z - 0.231), 0.018, 6)
    for j in range(round(27 * w)):
        u = x + rng.uniform(-w * 0.54, w * 0.54)
        v = rng.uniform(-0.476, -0.159)
        t = z + rng.uniform(-0.176, 0.10)
        a = rng.uniform(0, tau)
        points = [
            (u, v, t),
            (u + 0.048 * cos(a), v + 0.048 * sin(a), t + 0.084),
            (
                u + 0.144 * cos(a) - 0.036 * sin(a),
                v + 0.144 * sin(a) + 0.036 * cos(a),
                t - 0.031,
            ),
            (u + 0.058 * cos(a), v + 0.058 * sin(a), t - 0.055),
        ]
        center = (
            u + 0.075 * cos(a) + 0.04 * sin(a),
            v + 0.075 * sin(a) - 0.04 * cos(a),
            t + 0.016,
        )
        s.mesh(
            rng.choice(["Plants", "Forest", "Leaf", "Olive"]),
            points + [center],
            [(i, (i + 1) % 4, 4) for i in range(4)],
        )
        if j % 2 == 0:
            s.oval(
                rng.choice(["Petal", "Petal", "Blush", "Paper"]),
                u,
                v - 0.036,
                t + 0.052,
                0.044,
                0.052,
                0.059,
                5,
            )


def dress(s, box, j):
    x, z, w, h = box
    p = s.plan
    tone = "Limestone" if p.index % 4 in (0, 3) else "BrickRed"
    if p.lot["coat"] == "brick":
        s.select("Lintels")
        count = 9 if w >= 0.95 else 7
        pitch = (w + 0.123) / count
        for k in range(count):
            u = x + pitch * (k - 0.5 * (count - 1))
            height = 0.178 if k != count // 2 else 0.229
            mat = tone if k in (0, count // 2, count - 1) else "BrickRed"
            s.box(
                mat,
                u,
                -0.008,
                z + h + height * 0.5 + 0.003,
                pitch - 0.009,
                0.048,
                height,
            )
    if p.index % 3 == 2:
        s.select("UpperLights")
        for i in range(1, 6):
            if i == 3:
                continue
            u = x + (i / 6 - 0.5) * w
            s.box(p.lot["frame"], u, 0.091, z + h * 0.837, 0.02, 0.042, h * 0.302)
        for i in (0.747, 0.914):
            s.box(p.lot["frame"], x, 0.105, z + h * i, w - 0.177, 0.052, 0.022)
    if h > 2.12 and (j + p.index) % 4 == 2:
        s.select("WindowRail")
        for i in range(7):
            u = x + (i / 6 - 0.5) * (w + 0.081)
            s.rod("Iron", (u, -0.195, z - 0.039), (u, -0.195, z + 0.291), 0.013, 6)
        for sign in (-1, 1):
            u = x + sign * (w * 0.5 + 0.043)
            s.rod("Iron", (u, -0.195, z + 0.295), (u, 0.001, z + 0.295), 0.019, 6)
        s.rod(
            "Iron",
            (x - w * 0.5 - 0.051, -0.195, z + 0.295),
            (x + w * 0.5 + 0.051, -0.195, z + 0.295),
            0.017,
            7,
        )


def elevation(s):
    p = s.plan
    rows = p.lot["floors"]
    extra = p.lot["attic"]
    voids = [
        rectangle(x - w * 0.5, x + w * 0.5, z, z + h)
        for x, z, w, h in [v for row in rows for v in row] + ([extra] if extra else [])
    ]
    s.level = "F1"
    s.select("Facade")
    edge = [(0.003, spring(p)), (p.w - 0.003, spring(p))] + list(reversed(outline(p)))
    s.prism(p.wall, edge, 0, 0.316, voids)
    for i, row in enumerate(rows):
        s.level = "F" + str(i + 1)
        for j, box in enumerate(row):
            reveal(s, box, 5 * i + j)
            dress(s, box, j)
            choice = p.lot["flowers"]
            if (
                i < 2
                and choice == "row"
                or i == 0
                and choice == "single"
                and j == (len(row) - 1) // 2
            ):
                windowbox(s, box[0], box[1], box[2], p.index * 53 + i * 11 + j)
        if len(row) == 1 and p.w > 4.5:
            _, b, _, h = row[0]
            s.select("Roundels")
            for x in (0.171 * p.w, 0.829 * p.w):
                t = b + h * 0.5
                s.band("Ivory", x, t, 0.203, 0.287, 0, 2 * pi, -0.093, 0.027, 24)
                s.prism(
                    "Ink",
                    [
                        (x + 0.211 * cos(j * pi / 11), t + 0.211 * sin(j * pi / 11))
                        for j in range(22)
                    ],
                    -0.067,
                    0.008,
                )
        for a, b in zip(row, row[1:]):
            x = 0.5 * (a[0] + b[0])
            z = a[1] + a[3] - 0.11
            if (b[0] - b[2] * 0.5) - (a[0] + a[2] * 0.5) < 0.31:
                continue
            s.select("WallTies")
            s.box("Iron", x, -0.046, z, 0.034, 0.055, 0.457)
            s.rod("Iron", (x, -0.068, z), (x, 0.034, z), 0.052, 7)
            for sign in (-1, 1):
                s.bar(
                    "Iron",
                    (x, z + 0.201 * sign),
                    (x - 0.069 * sign, z + 0.293 * sign),
                    -0.046,
                    0.029,
                    0.049,
                )
    if extra:
        s.level = "F1"
        reveal(s, extra, 0)
    s.level = "House"
    s.select("Rain")
    x = 0.081 if p.index % 2 == 0 else p.w - 0.081
    s.rod("Zinc", (x, -0.098, 0.214), (x, -0.098, p.height - 0.077), 0.046, 9)
    s.rod("Zinc", (x, -0.098, 0.217), (x, -0.248, 0.098), 0.041, 9)
    for i in range(int(p.height / 1.94)):
        z = 0.493 + i * 1.94
        s.rod("Iron", (x, -0.098, z), (x, -0.098, z + 0.057), 0.053, 9)
        s.box("Iron", x, -0.043, z + 0.012, 0.097, 0.097, 0.051)
    ornament(s)


def make(s):
    p = s.plan
    MATERIALS.update(
        Bluestone=("777478", 0.83, 0, "stone"),
        StairCap=("acaa9d", 0.71, 0, "stone"),
        BrickRed=("844333", 0.88, 0, "stone"),
        Petal=("da2444", 0.7, 0, None),
        Blush=("fe9590", 0.76, 0, None),
    )
    if p.lot["coat"] == "brick":
        MATERIALS[p.wall] = (p.lot["wall"], 0.83, 0, None)
    if p.georgian:
        from .georgian import frontage

        frontage(s)
    else:
        ground(s)
        elevation(s)
    s.level = "House"
    s.select("Shell")
    d, h, w = p.depth, p.height, p.w
    for a, b in ((0.003, 0.221), (w - 0.221, w - 0.003)):
        s.block(p.wall, a, b, 0.316, d - 0.221, -0.155, h)
    s.block(p.wall, 0.003, w - 0.003, d - 0.221, d - 0.004, -0.155, h)
    s.block("Lead", 0.008, w - 0.008, 0.005, d - 0.005, -0.186, -0.154)
    heads = [max(v[1] + v[3] for v in row) for row in p.lot["floors"]]
    for i, z in enumerate(p.levels[1:]):
        if i:
            z = max(heads[i - 1] + 0.223, z)
        s.box("Oak", w * 0.5, d * 0.5, z - 0.089, w - 0.36, d - 0.78, 0.178)
    if p.georgian:
        from .georgian import roof as terrace_roof

        terrace_roof(s)
    elif p.lot["gable"]:
        pitched(s)
    else:
        from .roof import roof

        roof(s)
