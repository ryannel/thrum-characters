"""Small exterior kits placed relative to a storefront. All colours are material choices."""

import math
from random import Random


OPTIONS = {"awning", "sign", "barber", "boxes", "board", "shutter"}


def validate(lot):
    selected = lot.get("extras", [])
    if (
        not isinstance(selected, list)
        or any(not isinstance(i, str) for i in selected)
        or set(selected) - OPTIONS
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("Check shop extras")
    if "barber" in selected and (lot["shop"] != "General" or "boxes" in selected):
        raise ValueError("Barber stations need a general storefront without produce")
    if "shutter" in selected and (len(selected) > 1 or lot["shop"] == "Books"):
        raise ValueError(
            "A closed shop cannot block a private entry or have pavement items"
        )
    if "boxes" in selected and lot["shop"] in ("Tea", "Books"):
        raise ValueError("Keep the left entry clear")
    if "board" in selected and lot["shop"] == "Books":
        raise ValueError("Keep the residential entrance clear")
    if len(set(selected) & {"sign", "barber", "awning"}) > 1:
        raise ValueError("Choose a single overhead fixture")


def canopy(s, w, paint, z):
    s.select("Canvas")
    n = 2 * round(w / 1.065) + 1
    step = (w - 0.538) / n
    x = 0.269
    high = z - 0.571
    base = max(2.542, high - 0.568)
    for j in range(n):
        hue = paint if j % 2 == 0 else "Ivory"
        a = x + j * step
        b = a + step
        with s.along((b, 0), (b, 1)):
            s.bar(hue, (-0.209, high), (-1.322, base), step * 0.5, 0.035, step)
        c = (a + b) * 0.5
        valance = [(a, base + 0.008), (a, base - 0.091)]
        valance.extend(
            (c + step * 0.5 * math.cos(theta), base - 0.091 + 0.072 * math.sin(theta))
            for theta in [math.pi + math.pi * k / 8 for k in range(1, 9)]
        )
        valance.append((b, base + 0.008))
        s.prism(hue, valance, -1.34, -1.31)
    for u in (x + 0.036, w - x - 0.036):
        for pt in ((u, -0.218, high - 0.054), (u, -0.218, base - 0.27)):
            s.rod("Brass", pt, (u, -1.316, base - 0.023), 0.021, 8)
    s.rod("Brass", (x, -1.291, base - 0.052), (w - x, -1.291, base - 0.052), 0.019)


def swinging_sign(s, w, paint, z, barber):
    x = 0.342 if barber else w - 0.248
    s.select("ShopSign")
    top = z + 0.328
    s.rod("Iron", (x, -0.017, top), (x, -1.438, top), 0.039)
    s.rod("Iron", (x, -0.032, top + 0.442), (x, -0.97, top), 0.033)
    s.oval("Brass", x, -1.474, top, 0.079, 0.077, 0.077)
    cy = -1.034
    if barber:
        # A real helical pair of coloured ribbons around a vertical spindle.
        for h in (top - 0.812, top - 0.226):
            s.turned(
                "Brass", x, cy, [(h - 0.069, 0.147), (h, 0.176), (h + 0.067, 0.15)]
            )
        s.rod("Iron", (x, cy, top), (x, cy, top - 0.215), 0.036)
        for k, mat in enumerate(["Ivory", "Marine", "Ivory", "Red"]):
            segments = 32
            v = []
            for j in range(segments + 1):
                a = k * math.pi / 2 + j / segments * math.tau
                h = top - 0.782 + j / segments * 0.52
                for m in range(5):
                    angle = a + m * math.pi / 8
                    v.append(
                        (x + 0.127 * math.cos(angle), cy + 0.127 * math.sin(angle), h)
                    )
            s.mesh(
                mat,
                v,
                [(j, j + 1, j + 6, j + 5) for j in range(segments * 5) if j % 5 != 4],
            )
        s.oval("Light", x, cy, top - 0.982, 0.131, 0.131, 0.131, 12)
        return
    for v in (cy - 0.175, cy + 0.175):
        s.rod("Iron", (x, v, top), (x, v, top - 0.312), 0.015, 7)
    h = top - 0.58
    s.rod("Brass", (x - 0.086, cy, h), (x + 0.086, cy, h), 0.394, 24)
    s.rod(paint, (x - 0.092, cy, h), (x + 0.092, cy, h), 0.353, 24)
    with s.along((x, cy), (x, cy + 1)):
        for k in (-1, 1):
            s.bar(
                "Gold",
                (-0.181, h + k * 0.165),
                (0.181, h - k * 0.165),
                k * 0.099,
                0.066,
                0.015,
            )
            s.rod("Brass", (0, k * 0.105, h), (0, k * 0.128, h), 0.084, 12)


def produce(s, w):
    s.select("Crates", 0.004)
    rng = Random(s.plan.id)
    n = max(1, int((w / 2 - 0.936) / 0.77))
    for j in range(n):
        u = 0.746 + j * 0.776
        for sign in (-1, 1):
            for side in (-1, 1):
                s.box(
                    "Oak",
                    u + 0.306 * sign,
                    -0.619 + 0.238 * side,
                    0.42,
                    0.071,
                    0.068,
                    0.84,
                )
            for k in range(5):
                s.box(
                    "Boards",
                    u,
                    -0.619 + 0.264 * sign,
                    0.301 + 0.121 * k,
                    0.685,
                    0.057,
                    0.091,
                )
                s.box(
                    "Oak",
                    u + 0.338 * sign,
                    -0.619,
                    0.301 + 0.121 * k,
                    0.045,
                    0.58,
                    0.091,
                )
        s.box("Oak", u, -0.616, 0.662, 0.632, 0.494, 0.053)
        s.select("Baskets")
        for a in range(4):
            for b in range(3):
                x = u + 0.14 * (a - 1.5)
                y = -0.62 + 0.139 * (b - 1)
                height = rng.uniform(0.757, 0.794)
                hue = ["Leaf", "Flame", "Red", "Ochre"][j % 4]
                s.oval(hue, x, y, height, 0.078, 0.073, 0.079, 8)
                s.rod(
                    "Oak", (x, y, height + 0.06), (x - 0.006, y, height + 0.1), 0.01, 5
                )
        s.select("Crates", 0.004)


def board(s, w, paint):
    s.select("MarketBoard", 0.004)
    x = w - 0.886
    for sign in (-1, 1):
        for a in (-1, 1):
            s.rod(
                "Oak",
                (x + 0.323 * sign, -0.802 + a * 0.226, 0.012),
                (x + 0.323 * sign, -0.802, 1.139),
                0.032,
                6,
            )
    s.box("Oak", x, -0.914, 0.69, 0.686, 0.054, 0.849)
    s.box("Ink", x, -0.947, 0.69, 0.589, 0.018, 0.744)
    s.sign("TODAY", x, -0.959, 0.924, 0.453, 0.082, "Ivory", "BoardTitle")
    for j in range(6):
        w0 = 0.397 - 0.035 * (j % 3)
        s.box(
            "Linen", x - 0.223 + w0 * 0.5, -0.958, 0.801 - j * 0.067, w0, 0.005, 0.008
        )
        s.box("Gold", x + 0.188, -0.958, 0.801 - j * 0.067, 0.051, 0.005, 0.012)


def dress(s):
    p = s.plan
    s.level = "F0"
    w, z, paint = p.w, p.levels[1], p.lot["paint"]
    items = p.lot.get("extras", [])
    if "awning" in items:
        canopy(s, w, paint, z)
    if "sign" in items or "barber" in items:
        swinging_sign(s, w, paint, z, "barber" in items)
    if "boxes" in items:
        produce(s, w)
    if "board" in items:
        board(s, w, paint)
    if "shutter" in items:
        s.select("Shutters", 0.003)
        high = z - 0.634
        count = round(high / 0.085)
        for j in range(count):
            s.box(
                "Zinc",
                w / 2,
                -0.252,
                (j + 0.5) * high / count,
                w - 0.796,
                0.057,
                high / count - 0.004,
            )
        for sign in (-1, 1):
            s.box(
                "Iron",
                w / 2 + sign * (w - 0.81) / 2,
                -0.273,
                high / 2,
                0.081,
                0.09,
                high,
            )


def barber_window(s, lo, hi, top, number):
    """Clear plate glass, backed by a shallow, lit cutting station."""
    x = (lo + hi) * 0.5
    width = hi - lo
    paint = s.plan.lot["paint"]
    s.select("ShopWindow", 0.003)
    s.box(paint, x, 0.016, 0.219, width, 0.317, 0.438)
    s.box("Mahogany", x, -0.078, 0.448, width, 0.283, 0.057)
    s.box("Brass", x, -0.227, 0.444, width, 0.016, 0.029)
    count = max(2, round(width / 0.349))
    for j in range(count + 1):
        a = lo + width * j / count
        z = 0.45 if j in (0, count) else 2.405
        s.box(paint, a, -0.044, (z + top) / 2, 0.049, 0.097, top - z)
    for h in (0.512, 2.388, top - 0.036):
        s.box(paint, x, -0.044, h, width, 0.096, 0.073)
    for h in (0.619, 2.267, 2.298):
        s.box("Gold", x, -0.035, h, width, 0.012, 0.014)
    s.panel("Glazing", lo, hi, 0.014, 0.472, top)
    s.sign(
        "SHAVE" if not number else "HAIRCUT",
        x,
        -0.047,
        2.091,
        width * 0.66,
        0.194,
        "Ivory",
        "WindowType",
    )
    s.select("ChairBay")
    s.box("Plaster", x, 1.947, 1.81, width + 0.09, 0.112, 3.396)
    for u in (lo, hi):
        s.box("Oak", u, 1.035, 1.881, 0.048, 1.81, 3.578)
    for h in (0.132, top - 0.046):
        s.box("Floor", x, 0.975, h, width, 1.833, 0.097)
    # A gilt arch, wall sconces and a dark counter sit behind the chair.
    s.select("Mirror", 0.004)
    b = min(0.555, width * 0.363)
    for mat, y, r in (
        ("Brass", 1.852, b + 0.035),
        ("Mahogany", 1.816, b),
        ("Felt", 1.783, b - 0.039),
    ):
        crest = [(x - r, 0.991), (x + r, 0.991)]
        crest.extend(
            (x + r * math.cos(j * math.pi / 16), 1.69 + r * math.sin(j * math.pi / 16))
            for j in range(17)
        )
        s.prism(mat, crest, y - 0.021, y + 0.021)
    for sign in (-1, 1):
        u = x + sign * min(b + 0.146, width * 0.431)
        s.rod("Brass", (u, 1.793, 1.488), (u, 1.793, 1.811), 0.032)
        s.oval("Light", u, 1.792, 1.85, 0.077, 0.077, 0.129)
        s.light(u, 1.645, 1.823, 9, 0.114)
    s.box("Oak", x, 1.688, 0.637, width, 0.395, 0.888)
    s.box("Ink", x, 1.639, 1.078, width, 0.517, 0.059)
    for k in (-3, -2, 2, 3):
        a = x + width * k * 0.107
        h = 1.233 + (k % 2) * 0.079
        s.turned(
            "Marine" if k % 2 else "Rug",
            a,
            1.511,
            [(1.109, 0.049), (h, 0.049), (h + 0.027, 0.02)],
            10,
        )
        s.rod("Gold", (a, 1.511, h + 0.026), (a, 1.511, h + 0.065), 0.022, 8)
    s.select("BarberChair", 0.014)
    y = 0.933
    s.turned(
        "Iron", x, y, [(0.18, 0.371), (0.252, 0.348), (0.295, 0.152), (0.546, 0.11)], 16
    )
    s.turned("Brass", x, y, [(0.47, 0.139), (0.55, 0.142), (0.604, 0.212)], 12)
    s.box("Velvet", x, y, 0.698, 0.707, 0.763, 0.196)
    s.box("Velvet", x, 1.236, 1.03, 0.662, 0.157, 0.634)
    s.box("Velvet", x, 1.268, 1.475, 0.388, 0.133, 0.178)
    for sign in (-1, 1):
        a = x + sign * 0.351
        s.rod("Brass", (a, 0.691, 0.689), (a, 0.691, 0.975), 0.032, 8)
        s.rod("Brass", (a, 1.179, 0.689), (a, 1.179, 0.975), 0.032, 8)
        s.box("Mahogany", a, 0.933, 0.982, 0.122, 0.705, 0.092)
        s.rod(
            "Brass",
            (x + sign * 0.11, 1.278, 1.345),
            (x + sign * 0.11, 1.278, 1.407),
            0.02,
            8,
        )
        for k in range(3):
            s.rod(
                "Gold",
                (x + sign * 0.142, 1.155, 0.904 + 0.143 * k),
                (x + sign * 0.142, 1.139, 0.904 + 0.143 * k),
                0.019,
                8,
            )
    s.light(x, 0.48, 2.156, 14, 0.32)
