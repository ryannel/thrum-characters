"""Painted harbour fronts with cut masonry, real glazing and independent entry leaves."""

from math import pi, cos, sin
from random import Random
from ...surfaces import MATERIALS
from ..geometry import rectangle


def reveal(s, box, idx, *, register=True):
    x, z, w, h = box
    a, b = x - w * 0.5, x + w * 0.5
    p = s.plan
    frame = p.lot["frame"]
    s.select("Casements", 0.002)
    for sign in (-1, 1):
        s.box(frame, x + sign * (w * 0.5 - 0.026), 0.089, z + h * 0.5, 0.054, 0.124, h)
        s.box(
            frame,
            x + sign * (w * 0.5 - 0.069),
            0.119,
            z + h * 0.5,
            0.036,
            0.058,
            h - 0.088,
        )
    for v in (0.027, h - 0.027):
        s.box(frame, x, 0.089, z + v, w - 0.106, 0.12, 0.056)
    s.box(frame, x, 0.1, z + h * 0.5, 0.064, 0.091, h - 0.083)
    s.box(frame, x, 0.057, z + h * 0.5, 0.022, 0.021, h - 0.077)
    for fraction in (0.33, 0.67) if h > 1.3 and idx % 4 != 3 else (0.67,):
        s.box(
            frame,
            x,
            0.108,
            z + h * fraction,
            w - 0.119,
            0.076,
            0.067 if fraction > 0.4 else 0.024,
        )
    for sign in (-1, 1):
        for v in (0.16, 0.59, 0.9):
            s.rod(
                "Zinc",
                (x + sign * (w * 0.5 - 0.061), 0.065, z + v * h - 0.035),
                (x + sign * (w * 0.5 - 0.061), 0.065, z + v * h + 0.035),
                0.009,
                6,
            )
    s.select("Glass")
    s.panel("Glazing", a, b, 0.155, z, z + h)
    if register:
        s.windows.append(
            dict(
                center=(x, 0.155, z + h * 0.5),
                width=w,
                height=h,
                layer=s.level,
                node=s.key,
                front=True,
            )
        )
    s.select("Returns")
    key = p.index + idx * 17 + int(z * 4)
    backdrop = "Shadow"
    if key % 9 in (0, 1, 2, 5, 7):
        backdrop = "RoomHoney" if key % 3 == 0 else "RoomAmber"
        s.light(x, 0.716, z + 0.688 * h, 9.0 + key % 11, 0.18)
    s.panel(backdrop, a - 0.025, b + 0.025, 1.15, z - 0.022, z + h + 0.044)
    s.block("Ink", a, b, 0.24, 1.16, z + h, z + h + 0.047)
    s.block("Floor", a, b, 0.27, 1.16, z - 0.036, z)
    for side, u in enumerate((a, b)):
        s.box("Display", u, 0.705, z + h * 0.5, 0.029, 0.899, h)
        width = 0.075 + w * 0.027 * ((key + side) % 5)
        s.box(
            "Linen" if key % 2 == 0 else "Curtain",
            u + (1 - 2 * side) * width * 0.5,
            0.51,
            z + h * 0.5,
            width,
            0.038,
            h,
        )
        for k in range(3):
            s.box(
                "Ivory",
                u + (1 - 2 * side) * width * (k + 0.12) / 3,
                0.49,
                z + h * 0.5,
                0.016,
                0.018,
                h,
            )
    if key % 6 in (1, 2):
        s.block("Linen", a, b, 0.385, 0.407, z + h * (0.62 + 0.06 * (key % 4)), z + h)
    if key % 5 == 1:
        s.rod("Brass", (x, 0.83, z + h * 0.66), (x, 0.83, z + h), 0.009, 6)
        s.turned(
            "Light",
            x,
            0.83,
            [(z + h * 0.6, 0.103), (z + h * 0.669, 0.046), (z + h * 0.682, 0.022)],
            10,
        )
    s.select("Sills", 0.006)
    cap = "Ivory" if frame == "Ivory" else "Lead"
    s.box(cap, x, 0.054, z - 0.048, w + 0.136, 0.402, 0.096)
    s.box("Lead", x, 0.015, z - 0.007, w + 0.115, 0.284, 0.014)
    if p.lot["trade"] in ("Inn", "Bistro"):
        s.box(cap, x, -0.022, z - 0.125, w + 0.068, 0.19, 0.055)
        s.box(cap, x, -0.043, z + h + 0.047, w + 0.156, 0.165, 0.086)
        for sign in (-1, 1):
            s.box(
                cap,
                x + sign * (w * 0.5 + 0.036),
                -0.018,
                z + h * 0.5,
                0.068,
                0.078,
                h + 0.04,
            )


def stock(s, a, b, head, n):
    """Fill a shallow shop bay with shelves, goods and pendant lighting."""
    p = s.plan
    x = (a + b) * 0.5
    w = b - a
    rng = Random(p.index * 7 + n)
    trade = p.lot["trade"]
    s.select("Display")
    s.light(x, 0.539, head - 0.725, 38.0 + p.index % 17, 0.215)
    s.panel("ShopInterior", a - 0.02, b + 0.02, 1.31, 0.2, head + 0.1)
    for u in (a, b):
        s.box("Oak", u, 0.79, head * 0.5, 0.054, 1.08, head)
    s.box("Ink", x, 0.78, head, w, 1.07, 0.062)
    s.block("Oak", a, b, 0.29, 1.31, 0.36, 0.83)
    s.box("Boards", x, 0.74, 0.872, w, 0.98, 0.08)
    for j in range(2 if trade in ("Baker", "Cafe") else 3):
        high = 0.98 + j * 0.41
        s.box("Oak", x, 0.96, high - 0.04, w, 0.37, 0.075)
        count = max(3, round(w / 0.22))
        for i in range(count):
            u = a + w * (i + 0.54) / count
            if trade == "Baker":
                s.oval(
                    "Ochre" if (n + j + i) % 3 else "Terracotta",
                    u,
                    0.88,
                    high + 0.075,
                    0.087,
                    0.113,
                    0.067,
                    7,
                )
            elif trade == "Cafe":
                s.turned(
                    "Paper" if i % 2 else "Sage",
                    u,
                    0.86,
                    [(high, 0.05), (high + 0.104, 0.068)],
                    8,
                )
                s.rod(
                    "Mahogany",
                    (u, 0.86, high + 0.104),
                    (u, 0.86, high + 0.109),
                    0.056,
                    8,
                )
            else:
                tall = rng.uniform(0.22, 0.32)
                s.turned(
                    rng.choice(["Pine", "Mahogany", "Claret", "Olive"]),
                    u,
                    0.9,
                    [
                        (high, 0.048),
                        (high + tall * 0.62, 0.049),
                        (high + tall * 0.73, 0.023),
                        (high + tall, 0.02),
                    ],
                    7,
                )
                s.rod("Ivory", (u, 0.9, high + 0.045), (u, 0.9, high + 0.122), 0.05, 7)
    s.rod("Brass", (x, 0.66, head - 0.47), (x, 0.66, head), 0.014, 6)
    s.turned(
        "Light",
        x,
        0.66,
        [(head - 0.58, 0.122), (head - 0.49, 0.069), (head - 0.455, 0.024)],
        10,
    )


def bays(p):
    centres = [v[0] for v in p.first]
    door = p.entrance % len(centres)
    for i, x in enumerate(centres):
        reach = min(
            (x - centres[i - 1]) * 0.5 if i else x,
            (centres[i + 1] - x) * 0.5 if i + 1 < len(centres) else p.w - x,
        )
        w = min(2 * reach - 0.215, 1.56 if i == door else 1.77)
        top = p.course - 0.855
        yield i, x, w, 0.098 if i == door else 0.512, top, i == door


def storefront(s):
    p = s.plan
    s.level = "F0"
    w = p.w
    z = p.course
    front = p.front
    mat = p.wall if p.lot["trade"] not in ("Inn",) else "Stucco"
    openings = [
        rectangle(x - span * 0.5, x + span * 0.5, b, h)
        for i, x, span, b, h, entry in bays(p)
    ]
    s.select("Front")
    s.prism(mat, rectangle(0.002, w - 0.002, -0.155, z), 0, 0.312, openings)
    s.select("Plinth", 0.004)
    s.block("Lead", 0.003, w - 0.003, -0.047, 0.17, -0.16, 0.098)
    s.block("Limestone", 0.004, w - 0.004, -0.091, 0.074, z - 0.112, z - 0.055)
    s.block("Ivory", 0.002, w - 0.002, -0.152, 0.06, z - 0.055, z + 0.05)
    if mat == "Stucco":
        for j in range(1, 11):
            a = 0.104 + j * (z - 1.08) / 11
            start = 0
            for cut in openings:
                if cut[0][0] > start + 0.014:
                    s.block("Limestone", start, cut[0][0], -0.012, 0.001, a, a + 0.012)
                start = cut[1][0]
            s.block("Limestone", start, w - 0.002, -0.012, 0.001, a, a + 0.012)
    for i, x, span, b, t, entry in bays(p):
        a, c = x - span * 0.5, x + span * 0.5
        s.select("Doorcase" if entry else "StoreLights", 0.003)
        for u in (a + 0.04, c - 0.04):
            s.box(front, u, 0.035, (t + b) * 0.5, 0.082, 0.22, t - b)
        for v in (t - 0.047, b + 0.046, t - 0.48):
            s.box(front, x, 0.025, v, span, 0.17, 0.094)
        for j in range(1, 4):
            s.box(front, a + span * j / 4, 0.049, t - 0.246, 0.033, 0.096, 0.407)
        s.select("ShopGlass")
        s.panel("Glazing", a, c, 0.137, t - 0.5, t)
        if entry:
            s.select("Threshold", 0.008)
            s.box("Limestone", x, -0.128, 0.065, span + 0.115, 0.576, 0.13)
            s.box("Lead", x, -0.392, 0.057, span + 0.115, 0.063, 0.029)
            s.select("Entry", 0.004, pivot=(a + 0.08, 0.098, 0.117))
            s.block(front, a + 0.078, c - 0.078, 0.047, 0.144, 0.123, 0.79)
            for u in (a + 0.153, c - 0.153):
                s.box(front, u, 0.079, (0.79 + t - 0.52) * 0.5, 0.156, 0.129, t - 1.31)
            s.box(front, x, 0.063, t - 0.55, span - 0.16, 0.132, 0.136)
            s.box(front, x, 0.049, 0.79, span - 0.162, 0.149, 0.087)
            s.box("Ink", x, 0.039, 0.452, span - 0.336, 0.029, 0.482)
            s.box(front, x, 0.019, 0.451, span - 0.389, 0.029, 0.416)
            for k in (0.33, 0.667):
                s.box(
                    front, x, 0.068, 0.81 + (t - 1.414) * k, span - 0.31, 0.057, 0.032
                )
            s.box(front, x, 0.068, (t + 0.225) * 0.5, 0.038, 0.057, t - 1.414)
            s.box("Glazing", x, 0.107, (t + 0.225) * 0.5, span - 0.352, 0.01, t - 1.414)
            handle = c - 0.144
            s.rod("Brass", (handle, -0.035, 1.06), (handle, -0.035, 1.358), 0.021)
            for high in (1.061, 1.357):
                s.rod("Brass", (handle, -0.04, high), (handle, 0.039, high), 0.017, 8)
            s.select("Vestibule")
            s.panel("Ink", a, c, 1.0, 0.112, t)
            for u in (a, c):
                s.box("Mahogany", u, 0.625, t * 0.5, 0.05, 0.79, t)
        else:
            s.select("ShopGlass")
            s.panel("Glazing", a, c, 0.145, b, t - 0.47)
            s.select("Mullions", 0.002)
            s.box(front, x, 0.081, (t + b - 0.47) * 0.5, 0.046, 0.09, t - b - 0.47)
            for k in range(1, 3):
                s.box(
                    front,
                    x,
                    0.08,
                    b + (t - b - 0.48) * k / 3,
                    span - 0.13,
                    0.072,
                    0.036,
                )
            s.box("Limestone", x, -0.018, b - 0.042, span + 0.137, 0.349, 0.089)
            stock(s, a, c, t, i)
    banner = p.lot["label"]
    ink = (
        "Ink"
        if p.lot["frame"] == "Ink"
        or mat == "Stucco"
        or int(p.lot["wall"][:2], 16) > 175
        else "Gold"
    )
    if p.lot["trade"] in ("Cafe", "Bistro"):
        s.select("Ledger", 0.004)
        s.box(front, w * 0.5, -0.043, z - 0.483, min(6.7, w - 0.74), 0.116, 0.533)
        s.box("Brass", w * 0.5, -0.109, z - 0.229, min(6.6, w - 0.78), 0.018, 0.016)
        s.box("Brass", w * 0.5, -0.109, z - 0.728, min(6.6, w - 0.78), 0.018, 0.016)
        ink = "Ivory"
    s.sign(banner, w * 0.5, -0.118, z - 0.475, min(w - 0.96, 6.17), 0.287, ink)
    s.sign(
        str(2 * int(p.index % 49) + 1),
        0.259,
        -0.077,
        z - 0.452,
        0.304,
        0.197,
        ink,
        name="Number",
    )


def upper(s):
    p = s.plan
    top = p.height
    front = p.lot
    s.level = "F1"
    outline = rectangle(0.002, p.w - 0.002, p.course, top)
    openings = [
        rectangle(x - w * 0.5, x + w * 0.5, z, z + h)
        for row in front["floors"]
        for x, z, w, h in row
    ]
    if cap := front.get("gable"):
        x, b = cap["center"], cap["span"] * 0.5
        outline = (
            outline[:3] + [(x + b, top), (x, cap["apex"]), (x - b, top)] + outline[3:]
        )
        if box := front["attic"]:
            u, z, w, h = box
            openings.append(rectangle(u - w * 0.5, u + w * 0.5, z, z + h))
    s.select("Facade")
    s.prism(p.wall, outline, 0, 0.316, openings)
    for n, row in enumerate(front["floors"]):
        s.level = "F" + str(n + 1)
        for j, box in enumerate(row):
            reveal(s, box, 5 * n + j)
    if box := front.get("attic"):
        s.level = "F1"
        reveal(s, box, 0)
    s.level = "Roof"
    s.select("Cornice", 0.003)
    runs = [(0.003, p.w - 0.003)] if not cap else [(0.003, x - b), (x + b, p.w - 0.003)]
    for a, c in runs:
        if c - a < 0.021:
            continue
        for low, high, depth, mat in [
            (-0.204, -0.153, 0.076, "Ivory"),
            (-0.16, -0.069, 0.124, "Limestone"),
            (-0.078, 0.034, 0.21, "Ivory"),
        ]:
            s.block(mat, a, c, -depth, 0.036, top + low, top + high)
        if front["trade"] == "Inn":
            count = max(1, round((c - a) / 0.304))
            for j in range(count):
                s.box(
                    "Ivory",
                    a + (c - a) * (j + 0.5) / count,
                    -0.043,
                    top - 0.24,
                    min(0.13, (c - a) * 0.49),
                    0.164,
                    0.114,
                )
        s.rod("Zinc", (a, -0.192, top + 0.018), (c, -0.192, top + 0.018), 0.07, 8)
    s.select("Rainwater")
    u = p.w - 0.074 if p.index % 2 == 0 else 0.074
    s.rod("Zinc", (u, -0.117, 0.225), (u, -0.117, top - 0.293), 0.045, 9)
    s.rod("Zinc", (u, -0.117, top - 0.293), (u, -0.208, top + 0.019), 0.045, 9)
    s.rod("Zinc", (u, -0.117, 0.225), (u, -0.242, 0.086), 0.044, 9)
    for j in range(int(top / 1.49)):
        z = 0.53 + j * 1.49
        s.rod("Iron", (u, -0.117, z), (u, -0.117, z + 0.053), 0.051, 8)
        s.box("Iron", u, -0.046, z + 0.021, 0.06, 0.12, 0.048)
    if cap:
        s.select("Pediment", 0.006)
        for side in (-1, 1):
            s.bar("Zinc", (x + side * b, top), (x, cap["apex"]), -0.029, 0.135, 0.194)
        v = cap["apex"] - 1.32
        s.band("Ivory", x, v, 0.205, 0.335, 0, 2 * pi, -0.095, 0.015, 24)
        s.prism(
            "Ink",
            [
                (x + 0.206 * cos(j * pi / 12), v + 0.206 * sin(j * pi / 12))
                for j in range(24)
            ],
            -0.039,
            0.038,
        )
        for j in range(4):
            s.box("Zinc", x, -0.054, v + (j - 1.5) * 0.084, 0.346, 0.04, 0.019)
        s.rod("Iron", (x, -0.098, v), (x, -0.558, v), 0.036)
        s.rod("Iron", (x, -0.556, v), (x, -0.556, v - 0.284), 0.016, 6)


def construct(s):
    from .roof import roof

    p = s.plan
    MATERIALS.update(
        RoomAmber=("1d1923", 0.86, 0, None),
        RoomHoney=("23201c", 0.86, 0, None),
        ShopInterior=("28221e", 0.88, 0, None),
    )
    MATERIALS[p.wall] = (p.lot["wall"], 0.79, 0, "stone")
    if p.canal:
        from .canal import make

        return make(s)
    storefront(s)
    upper(s)
    s.level = "House"
    s.select("PartyWalls")
    d, h, w = p.depth, p.height, p.w
    for a, b in ((0.002, 0.225), (w - 0.225, w - 0.002)):
        s.block("Stucco", a, b, 0.31, d - 0.22, -0.155, h)
    s.block(p.wall, 0.002, w - 0.002, d - 0.22, d, -0.155, h)
    s.block("Lead", 0.008, w - 0.008, 0.005, d - 0.005, -0.186, -0.154)
    for z in p.levels[1:]:
        s.box("Oak", w * 0.5, d * 0.5, z - 0.089, w - 0.36, d - 0.485, 0.178)
    roof(s)
