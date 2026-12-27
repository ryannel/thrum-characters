"""One street elevation shared by the shell and the enterable house."""

from random import Random
from .geometry import rectangle
from .plan import FLOOR


def sash(s, x, z, width, height, index, exterior=True, blind=False):
    a = width / 2
    columns, rows = (
        s.plan.lot.get("front", {}).get("joinery", [3, 4]) if exterior else (3, 4)
    )
    s.select("Sashes", 0.002)
    for sign in (-1, 1):
        s.box(
            "Ivory", x + sign * (a - 0.026), 0.105, z + height / 2, 0.055, 0.092, height
        )
    for h in (0.03, height * 0.5, height - 0.03):
        s.box("Ivory", x, 0.105, z + h, width, 0.098, 0.067)
    for h in (0.25, 0.75) if rows == 4 else ():
        s.box("Ivory", x, 0.125, z + height * h, width - 0.08, 0.037, 0.021)
    for i in (-1, 1) if columns == 3 else (0,) if columns == 2 else ():
        s.box(
            "Ivory",
            x + i * width / 6,
            0.115,
            z + height * 0.5,
            0.022,
            0.042,
            height - 0.08,
        )
    s.select("Glass")
    s.panel("Glazing", x - a, x + a, 0.155, z, z + height)
    s.windows.append(
        dict(
            center=s.world(x, 0.155, z + height / 2),
            width=width,
            height=height,
            layer=s.level,
            node=s.key,
            front=exterior,
        )
    )
    if blind:
        s.select("WindowDepth")
        s.panel("Shadow", x - a - 0.04, x + a + 0.04, 0.46, z - 0.05, z + height + 0.05)
        # Recessed drapery and a shallow ceiling return give parallax at street level.
        s.box("Ink", x, 0.36, z + height, width + 0.09, 0.26, 0.034)
        for side in (-1, 1):
            s.box("Display", x + side * a, 0.36, z + height / 2, 0.028, 0.25, height)
            w = width * (0.073 + 0.024 * ((index + int(z) + side) % 5))
            s.box(
                "Curtain",
                x + side * (a - w / 2),
                0.303,
                z + height / 2,
                w,
                0.044,
                height,
            )
        if (index + int(z)) % 3 == 0:
            s.box("Mortar", x, 0.284, z + height * 0.86, width, 0.024, height * 0.28)
    s.select("Dressings", 0.004)
    s.box("Limestone", x, 0.046, z - 0.06, width + 0.27, 0.412, 0.12)
    s.box("Ivory", x, -0.052, z - 0.135, width + 0.16, 0.172, 0.037)
    finish = s.plan.lot["finish"]
    if finish in ("BrownBrick", "Brick"):
        for j in range(11):
            u = (j - 5) * (width + 0.2) / 11
            s.box(
                "Limestone" if j == 5 and finish == "Brick" else "Red",
                x + u,
                -0.028,
                z + height + 0.094 - 0.035 * (abs(j - 5) / 5) ** 2,
                (width + 0.2) / 11 - 0.005,
                0.065,
                0.185,
            )
    else:
        for i in (-1, 1):
            s.box(
                "Limestone",
                x + i * (a + 0.06),
                -0.033,
                z + height / 2,
                0.121,
                0.078,
                height,
            )
        s.box("Limestone", x, -0.046, z + height + 0.076, width + 0.28, 0.112, 0.156)
        s.box("Ivory", x, -0.074, z + height + 0.164, width + 0.36, 0.17, 0.045)


def exterior(s):
    p = s.plan
    w = p.w
    finish = p.lot["finish"]
    for i, row in enumerate(p.lot["floors"], 1):
        s.level = f"F{i}"
        floor = p.levels[i]
        top = (p.levels + [p.height])[i + 1]
        s.select("Front")
        s.prism(
            finish,
            rectangle(0, w, floor, top),
            0,
            0.265,
            [rectangle(x - a / 2, x + a / 2, z, z + h) for x, z, a, h in row],
        )
        for j, (x, z, a, h) in enumerate(row):
            sash(s, x, z, a, h, j, blind=p.mode == "shell")
        s.select("Dressings", 0.004)
        if finish == "Bath":
            for j in range(round((top - floor) / 0.33)):
                for end in (-1, 1):
                    span = 0.28 + 0.13 * (j % 2)
                    s.box(
                        "Bath",
                        w / 2 + end * (w - span) / 2,
                        -0.057,
                        floor + (j + 0.5) * 0.33,
                        span,
                        0.132,
                        0.32,
                    )
        if finish not in ("Brick", "BrownBrick"):
            s.box(finish, w / 2, -0.04, floor + 0.035, w, 0.09, 0.07)
    s.level = "Roof"
    s.select("Cornice", 0.003)
    z = p.height
    mat = "BrownBrick" if finish == "BrownBrick" else "Limestone"
    for dz, depth, h in [
        (-0.32, 0.105, 0.094),
        (-0.20, 0.135, 0.17),
        (-0.063, 0.232, 0.115),
        (0.019, 0.298, 0.05),
    ]:
        s.box(mat, w / 2, -depth / 2, z + dz, w, depth, h)
    n = round(w / 0.32)
    for j in range(n):
        s.box(mat, w * (j + 0.5) / n, -0.133, z - 0.174, 0.112, 0.166, 0.162)
    s.select("Drain")
    u = w - 0.087
    s.rod("Iron", (u, -0.115, 0.20), (u, -0.115, 4.52), 0.052)
    s.rod("Iron", (u, -0.115, 4.52), (u, -0.074, 4.74), 0.052)
    s.rod("Iron", (u, -0.074, 4.74), (u, -0.074, z - 0.255), 0.052)
    for i in range(1, int(z), 2):
        a = -0.074 if i > 4.5 else -0.115
        s.rod("Iron", (u, a, i - 0.041), (u, a, i + 0.041), 0.068)
    shop(s)


def shop_leaf(s, x0, x1, z, height, y, role, opaque=False):
    """Two independent entrances where a shop shares its lot with apartments."""
    x = (x0 + x1) / 2
    span = x1 - x0
    paint = s.plan.lot["paint"]
    s.select(role, 0.002, (x0, y + 0.045, z))
    s.doors[s.key] = dict(
        origin=s.part.pivot,
        axis=[0, 0, 1],
        degrees=90,
        role=role,
        clear_width=span - 0.10,
        level=s.level,
    )
    if opaque:
        s.box(paint, x, y, z + height / 2, span - 0.014, 0.086, height - 0.018)
        for sign in (-1, 1):
            for k in (0.53, 1.56):
                s.box(
                    paint,
                    x + sign * span * 0.22,
                    y - 0.055,
                    z + k,
                    span * 0.36,
                    0.026,
                    0.72,
                )
                s.box(
                    paint,
                    x + sign * span * 0.22,
                    y - 0.071,
                    z + k,
                    span * 0.29,
                    0.016,
                    0.65,
                )
        s.box("Brass", x, y - 0.077, z + 1.18, 0.27, 0.055, 0.072)
    else:
        for side in (-1, 1):
            s.box(
                paint,
                x + side * (span / 2 - 0.067),
                y,
                z + height / 2,
                0.12,
                0.082,
                height - 0.018,
            )
        s.box(paint, x, y, z + 0.27, span - 0.04, 0.08, 0.51)
        s.box(paint, x, y, z + height - 0.08, span - 0.04, 0.085, 0.15)
        s.box(paint, x, y, z + 1.06, span - 0.04, 0.083, 0.069)
        s.panel("Glazing", x0 + 0.055, x1 - 0.055, y, z + 0.49, z + height - 0.11)
    u = x1 - 0.115
    s.rod("Gold", (u, y - 0.103, z + 0.97), (u, y - 0.103, z + 1.31), 0.018)
    for dz in (0.97, 1.31):
        s.rod("Brass", (u, y - 0.103, z + dz), (u, y, z + dz), 0.019)


def shop(s):
    p = s.plan
    s.level = "F0"
    w = p.w
    z = p.levels[1]
    paint = p.lot["paint"]
    kind = p.lot["shop"]
    split = kind == "Books"
    s.select("Fascia", 0.005)
    for center, depth, h, material in [
        (z - 0.28, 0.24, 0.63, paint),
        (z - 0.59, 0.33, 0.083, paint),
        (z + 0.07, 0.34, 0.114, paint),
        (z + 0.167, 0.4, 0.077, "Lead"),
    ]:
        s.box(material, w / 2, -depth / 2, center, w - 0.16, depth, h)
    s.sign(p.lot["label"], w / 2, -0.245, z - 0.28, w - 1.08, 0.226)
    left = 0.31
    right = w - 0.31
    if split:
        bays = [
            ("ShopDoor", left, left + 1.18),
            ("Display", left + 1.18, w - 1.75),
            ("HomeDoor", w - 1.75, right),
        ]
    elif kind == "Tea":
        bays = [("ShopDoor", left, 1.6), ("Display", 1.6, right)]
    else:
        bays = [
            ("Display", left, w / 2 - 0.69),
            ("ShopDoor", w / 2 - 0.69, w / 2 + 0.69),
            ("Display", w / 2 + 0.69, right),
        ]
    top = z - 0.63
    s.select("Front")
    for x0, x1 in [(0, left), (right, w)]:
        s.block(p.lot["finish"], x0, x1, 0, 0.26, 0, z)
    s.block(paint, left, right, 0, 0.26, top, z)
    for i, x in enumerate([left] + [hi for _, _, hi in bays]):
        s.select("Piers", 0.004)
        s.box(paint, x, -0.004, top / 2, 0.184, 0.39, top)
        s.box(paint, x, -0.202, top / 2, 0.112, 0.053, top - 0.38)
        for z0, depth, h in [
            (0.21, 0.5, 0.42),
            (0.47, 0.467, 0.07),
            (top - 0.14, 0.48, 0.22),
            (top - 0.315, 0.46, 0.075),
        ]:
            s.box(paint, x, -0.019, z0, 0.265, depth, h)
        if i in (0, len(bays)):
            s.box(paint, x, -0.17, z - 0.25, 0.31, 0.29, 0.82)
            s.select("Finials")
            s.rod(paint, (x, -0.32, z + 0.118), (x, -0.027, z + 0.118), 0.157, 18)
            s.rod("Gold", (x, -0.327, z - 0.02), (x, -0.319, z - 0.02), 0.05)
    s.select("Fillets")
    for h in (z - 0.517, z - 0.048):
        s.box("Brass", w / 2, -0.246, h, w - 0.966, 0.017, 0.016)
    # A hanging lantern takes 0.91 m. Lower shop heads leave it in the entry path.
    for u in (0.644, w - 0.644) if top >= 3.08 else ():
        s.rod("Gold", (u, -0.061, top - 0.36), (u, -0.425, top - 0.36), 0.022, 8)
        s.turned(
            "Iron",
            u,
            -0.391,
            [
                (top - 0.54, 0.133),
                (top - 0.497, 0.123),
                (top - 0.451, 0.033),
                (top - 0.34, 0.026),
            ],
            8,
        )
        s.turned("Light", u, -0.391, [(top - 0.832, 0.084), (top - 0.549, 0.113)], 8)
        s.turned(
            "Iron",
            u,
            -0.391,
            [(top - 0.91, 0.027), (top - 0.844, 0.096), (top - 0.824, 0.095)],
            8,
        )
        for side in (-1, 1):
            s.rod(
                "Iron",
                (u + side * 0.079, -0.444, top - 0.842),
                (u + side * 0.101, -0.45, top - 0.531),
                0.012,
                6,
            )
    for index, (role, lo, hi) in enumerate(bays):
        x0, x1 = lo + 0.092, hi - 0.092
        x = (x0 + x1) / 2
        span = x1 - x0
        if role == "Display":
            if "barber" in p.lot.get("extras", []):
                from .shopfit import barber_window

                barber_window(s, x0, x1, top, index)
                continue
            s.select("ShopWindow", 0.003)
            s.box(paint, x, 0.016, 0.391, span, 0.317, 0.782)
            s.box(paint, x, -0.072, 0.79, span, 0.26, 0.084)
            n = max(1, round(span / 1.1))
            for j in range(n):
                u = x0 + span * (j + 0.5) / n
                s.box(paint, u, -0.146, 0.422, span / n - 0.083, 0.055, 0.48)
                s.box(paint, u, -0.182, 0.422, span / n - 0.17, 0.04, 0.389)
            count = max(2, round(span / 0.56))
            for j in range(count + 1):
                u = x0 + span * j / count
                s.box(paint, u, -0.044, (top + 0.8) * 0.5, 0.045, 0.089, top - 0.8)
            for h in (0.81, 1.4, 2.1, 2.8, top - 0.035):
                s.box(paint, x, -0.043, h, span, 0.092, 0.049)
            s.panel("Glazing", x0, x1, 0.012, 0.8, top)
            goods(s, x0, x1, index)
            continue
        s.select("Portals", 0.003)
        s.box("Limestone", x, 0.071, 0.06, span, 0.46, 0.12)
        for sign in (-1, 1):
            s.box(
                paint,
                x + sign * (span - 0.063) / 2,
                0.118,
                (top + 0.12) / 2,
                0.063,
                0.316,
                top - 0.12,
            )
        s.box(paint, x, 0.102, 2.67, span, 0.264, 0.14)
        s.box(paint, x, 0.142, top - 0.052, span, 0.22, 0.11)
        for i in (-1, 0, 1):
            s.box(
                paint,
                x + span * i * 0.25,
                0.106,
                (top + 2.7) / 2,
                0.032,
                0.066,
                top - 2.7,
            )
        s.panel("Glazing", x0, x1, 0.15, 2.69, top)
        shop_leaf(
            s, x0 + 0.065, x1 - 0.065, FLOOR, 2.48, 0.139, role, role == "HomeDoor"
        )
        if p.mode == "shell":
            s.select("WindowDepth")
            s.box("Shadow", x, 1.731, (top + 0.12) / 2, span + 0.11, 0.068, top - 0.12)
            for u in (x0, x1):
                s.box("Oak", u, 0.98, (top + 0.12) / 2, 0.046, 1.487, top - 0.12)
            s.box("Floor", x, 0.86, 0.053, span, 1.59, 0.131)


def goods(s, x0, x1, number):
    rng = Random(s.plan.id + str(number))
    s.select("Merchandise")
    span = x1 - x0
    x = (x0 + x1) / 2
    kind = s.plan.lot["shop"]
    if s.plan.mode == "shell":
        s.box("Shadow", x, 1.32, 2.084, span + 0.08, 0.069, 2.943)
        for u in (x0, x1):
            s.box("Mahogany", u, 0.728, 2.122, 0.013, 1.257, 2.693)
        s.box("Ink", x, 0.73, 3.447, span, 1.341, 0.124)
    colors = ["Cream", "Rug", "Navy", "Felt", "Sage", "Olive", "Claret", "Gold"]
    for row in range({"Bakery": 3, "Produce": 2, "General": 3, "Tea": 3}.get(kind, 2)):
        height = 0.853 + row * (0.23 if kind == "Books" else 0.532)
        y = 0.196 + row * 0.163
        s.box("Oak", x, y, height, span, 0.289, 0.067)
        s.box("Brass", x, y - 0.144, height + 0.025, span, 0.017, 0.012)
        z = height + 0.034
        if kind == "Produce":
            for j in range(3):
                u = x + span * (j - 1) / 3
                for a in (-1, 1):
                    s.box(
                        "Oak",
                        u,
                        y + 0.119 * a,
                        z + 0.054,
                        span / 3 - 0.01,
                        0.036,
                        0.108,
                    )
                hue = ["Leaf", "Flame", "Plants", "Terracotta", "Ochre", "Russet"][
                    (j + row * 2 + number) % 6
                ]
                for k in range(6):
                    s.oval(
                        hue,
                        u + (k % 4 - 1.5) * 0.136,
                        y + rng.uniform(-0.031, 0.057),
                        z + 0.12 + 0.103 * (k // 4),
                        0.081,
                        0.075,
                        0.079,
                        6,
                    )
        elif kind == "Bakery":
            for j in range(5):
                u = x + span * (j - 2) / 5
                s.oval(
                    "Cream" if j % 2 else "Ochre",
                    u,
                    y,
                    z + 0.089,
                    0.191,
                    0.132,
                    0.095 if row else 0.142,
                    8,
                )
                for k in (-1, 0, 1):
                    s.rod(
                        "Limestone",
                        (u + k * 0.077 - 0.027, y - 0.096, z + 0.139),
                        (u + k * 0.077 + 0.025, y + 0.065, z + 0.185),
                        0.014,
                        5,
                    )
        elif kind == "Tea":
            n = round(span / 0.296)
            for j in range(n):
                u = x + span * ((j + 0.5) / n - 0.5)
                h = rng.uniform(0.27, 0.382)
                c = rng.choice(["Pine", "Cream", "Rug", "Gold", "Plum"])
                s.rod(c, (u, y, z), (u, y, z + h), 0.109, 10)
                s.rod("Brass", (u, y, z + h - 0.034), (u, y, z + h + 0.013), 0.116, 10)
                s.box("Paper", u, y - 0.103, z + 0.148, 0.121, 0.011, 0.078)
        elif kind == "Draper":
            n = round(span / 0.211)
            for j in range(n):
                u = x + span * ((j + 0.5) / n - 0.5)
                h = rng.uniform(0.42, 1.14) if row else rng.uniform(0.26, 0.41)
                s.rod(rng.choice(colors), (u, y, z), (u, y, z + h), 0.091, 9)
                s.rod("Gold", (u, y, z + 0.121), (u, y, z + 0.155), 0.094, 9)
        elif kind == "Books" and getattr(s, "detail", None):
            from .detail.books import row as volumes

            volumes(s, x0 + 0.009, x1 - 0.009, y - 0.084, z, rng, True)
            s.select("Merchandise")
        else:
            size = 0.064 if kind == "Books" else 0.344
            n = round(span / size)
            for j in range(n):
                u = x0 + span * (j + 0.5) / n
                h = rng.uniform(0.188, 0.364)
                mat = rng.choice(colors)
                s.box(mat, u, y, z + h / 2, span / n * 0.93, 0.165, h)
                s.box(
                    "Paper" if kind == "General" else "Gold",
                    u,
                    y - 0.084,
                    z + h * 0.63,
                    span / n * 0.57,
                    0.006,
                    0.072 if kind == "General" else 0.022,
                )
    for i in (-1, 1):
        u = x + i * span * 0.27
        s.rod("Iron", (u, 0.53, 2.65), (u, 0.53, 3.55), 0.011, 8)
        s.rod("Gold", (u, 0.53, 2.60), (u, 0.53, 2.65), 0.123, 16)
        s.turned("Light", u, 0.53, [(2.453, 0.046), (2.49, 0.082), (2.60, 0.075)], 12)
        s.light(u, 0.54, 2.38, 11)
