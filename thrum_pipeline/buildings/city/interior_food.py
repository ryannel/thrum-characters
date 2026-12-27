"""Small food-retail kits. All heights are measured above the finished floor."""

from random import Random
from math import sin, cos, pi
from .interior_trade import cabinet, drum, tin
from .interior_fit import plant
from ..surfaces import MATERIALS


def bread(s, x, y, z, kind=0):
    """A domed crust, flat base and a row of scores following the top edge."""
    s.select("Bread")
    if kind == 2:
        s.oval("Butter", x, y, z + 0.046, 0.109, 0.089, 0.056, 10)
        s.oval("Rye", x, y, z + 0.078, 0.095, 0.075, 0.038, 10)
        s.oval("Linen", x, y, z + 0.098, 0.084, 0.064, 0.023, 10)
        s.oval("Berry", x, y, z + 0.124, 0.034, 0.034, 0.028, 8)
        return
    material = "Rye" if kind else "Crust"
    rx = 0.183 if kind else 0.232
    ry = 0.135 if kind else 0.096
    rz = 0.12 if kind else 0.082
    s.oval(material, x, y, z + rz * 0.75, rx, ry, rz, 14)
    for k in (-1, 0, 1):
        a, b = x + k * rx * 0.461, z + rz * (1.65 if k else 1.733)
        s.oval("Butter", a, y, b, 0.018, ry * 0.433, rz * 0.114, 8)


def condiment(s, x, y, z, look):
    s.select("Ticket")
    s.box("Ink", x, y, z, 0.191, 0.022, 0.09)
    s.box("Linen", x, y - 0.012, z + 0.018, 0.136, 0.004, 0.014)
    s.box(look, x, y - 0.012, z - 0.014, 0.086, 0.004, 0.012)


def bakery(s, z):
    p = s.plan
    with s.along((0.24, 0), (0.24, 1)):
        cabinet(s, 5.23, -0.328, z, 5.49, 0.556, 0.747, "Claret", 9)
        s.select("BreadRack")
        s.box("Ivory", 5.23, -0.076, z + 1.605, 5.43, 0.123, 1.763)
        for k in range(4):
            x = 2.544 + 1.791 * k
            s.box("Oak", x, -0.215, z + 1.62, 0.075, 0.36, 1.771)
        s.box("Oak", 5.23, -0.289, z + 2.55, 5.559, 0.502, 0.123)
        for row in range(4):
            h = z + 0.801 + row * 0.43
            s.select("BreadRack")
            s.box("Oak", 5.23, -0.329, h, 5.477, 0.403, 0.043)
            s.box("Oak", 5.23, -0.532, h + 0.076, 5.477, 0.029, 0.03)
            for k in range(3):
                x = 3.445 + 1.791 * k
                for a in (-0.533, 0, 0.533):
                    bread(s, x + a, -0.369, h + 0.032, (row + k) % 2)
                condiment(s, x, -0.553, h + 0.038, "Gold")
        s.select("BakerMenu")
        s.box("Claret", 5.23, -0.297, z + 2.873, 5.474, 0.437, 0.55)
        s.sign(
            "R Y E     /     W H E A T     /     O A T",
            5.23,
            -0.522,
            z + 2.865,
            4.817,
            0.165,
            "Ivory",
            "Loaves",
        )
    with s.along((p.stair_x - 0.06, 8.5), (p.stair_x - 0.06, 7.5)):
        x = 3.49
        cabinet(s, x, -1.07, z, 3.83, 0.617, 0.764, "Marine", 6)
        cabinet(s, x, -0.173, z, 4.067, 0.282, 1.017, "Marine", 6)
        for j in range(2):
            h = z + 0.764 + j * 0.341
            s.select("Showcase")
            s.box("Mahogany", x, -1.047, h + 0.016, 3.735, 0.605, 0.031)
            for k in range(6):
                a = x + (k - 2.5) * 0.604
                s.box("Tile", a, -1.136, h + 0.048, 0.564, 0.322, 0.03)
                if (k + j) % 2:
                    bread(s, a, -1.147, h + 0.075)
                else:
                    for m in (-1, 1):
                        bread(s, a + m * 0.127, -1.157, h + 0.071, 2)
                condiment(s, a, -1.332, h + 0.067, "Ivory")
        s.select("Showcase")
        for a in (-1.84, 0, 1.84):
            for y in (-1.366, -0.76):
                s.box("Brass", x + a, y, z + 1.103, 0.031, 0.03, 0.69)
        for h in (0.786, 1.11, 1.448):
            s.box("Brass", x, -1.374, z + h, 3.77, 0.029, 0.031)
        s.panel("Glazing", x - 1.833, x + 1.833, -1.367, z + 0.789, z + 1.443)
        s.box("Tile", x, -1.052, z + 1.474, 3.833, 0.704, 0.053)
        for k in (-1, 0, 1):
            tin(
                s, x + 1.13 + k * 0.211, -1.032, z + 1.502, ("Plum", "Sage", "Olive")[k]
            )
        for a in (-1, 0, 1):
            s.select("CakeMenu")
            u = x + 1.069 * a
            s.box("Gold", u, -0.052, z + 2.213, 1.01, 0.066, 1.391)
            s.box("Forest", u, -0.082, z + 2.213, 0.961, 0.056, 1.346)
            s.sign(
                ("TARTS", "CAKES", "BUNS")[a + 1],
                u,
                -0.116,
                z + 2.612,
                0.787,
                0.124,
                "Linen",
                f"Bakes{a + 1}",
            )
            for j in range(7):
                s.box(
                    "Linen",
                    u - 0.095,
                    -0.112,
                    z + 2.419 - 0.113 * j,
                    0.36 + j % 3 * 0.045,
                    0.008,
                    0.015,
                )
                s.box(
                    "Butter",
                    u + 0.298,
                    -0.112,
                    z + 2.419 - 0.113 * j,
                    0.112,
                    0.008,
                    0.019,
                )
    plant(s, 1.047, 8.108, z, 1.7)


def bakehouse(s, x, z):
    s.select("Oven", 0.004)
    s.box("Iron", x, -0.279, z + 0.596, 1.441, 0.507, 1.19)
    for i in range(2):
        h = z + 0.297 + i * 0.571
        s.box("Nickel", x, -0.542, h, 1.389, 0.074, 0.534)
        s.box("Iron", x - 0.124, -0.586, h, 1.019, 0.051, 0.451)
        s.box("Shadow", x - 0.124, -0.612, h, 0.951, 0.015, 0.339)
        s.box("Flame", x - 0.124, -0.623, h - 0.116, 0.876, 0.014, 0.025)
        s.rod(
            "Brass",
            (x - 0.532, -0.682, h + 0.147),
            (x + 0.293, -0.682, h + 0.147),
            0.023,
        )
        for a in (-0.532, 0.293):
            s.rod(
                "Brass", (x + a, -0.682, h + 0.147), (x + a, -0.602, h + 0.147), 0.023
            )
        for dh in (-0.122, 0.094):
            s.rod("Iron", (x + 0.53, -0.547, h + dh), (x + 0.53, -0.638, h + dh), 0.071)
            s.box("Ivory", x + 0.528, -0.64, h + dh + 0.034, 0.014, 0.009, 0.038)
    s.box("Zinc", x, -0.299, z + 1.242, 1.551, 0.56, 0.117)
    s.box("Zinc", x, -0.167, z + 1.516, 0.514, 0.306, 0.51)


def fruit_box(s, x, y, z, kind):
    """One reusable 84 cm slatted produce crate with packed staggered rows."""
    s.select("FruitCrates")
    s.box("Oak", x, y, z + 0.021, 0.835, 0.497, 0.042)
    for sign in (-1, 1):
        a = x + sign * 0.395
        s.box("Boards", a, y, z + 0.115, 0.037, 0.493, 0.228)
        for t in (1, -1):
            s.box("Oak", a, y + 0.213 * t, z + 0.113, 0.05, 0.05, 0.226)
        for h in (0.059, 0.157):
            s.box("Boards", x, y + sign * 0.25, z + h, 0.824, 0.025, 0.072)
    s.select("Fruit")
    rng = Random(f"{x:.3f}{kind}{z:.3f}")
    for j in range(3):
        for i in range(5 - j % 2):
            a = x + (i - 2 + 0.5 * (j % 2)) * 0.141
            b = y + (j - 1) * 0.134
            r = rng.uniform(0.058, 0.071)
            h = z + 0.153 + rng.uniform(-0.011, 0.011) + (0.036 if j == 1 else 0)
            s.oval(kind, a, b, h, r, r, r * 1.065, 8)
            s.rod("Mahogany", (a, b, h + 0.048), (a + 0.01, b, h + 0.085), 0.005, 5)
            if (j + i) % 2:
                s.oval("Leaf", a + 0.027, b, h + 0.078, 0.031, 0.014, 0.011, 5)
    condiment(s, x, y - 0.272, z + 0.105, "Gold")


def scales(s, x, y, z):
    s.select("Scales")
    s.turned(
        "Pine",
        x,
        y,
        [(z, 0.166), (z + 0.068, 0.181), (z + 0.089, 0.13), (z + 0.347, 0.093)],
        16,
    )
    drum(s, "Brass", x, y, z + 0.347, 0.069, 0.096)
    for m, b, r in [
        ("Pine", 0.134, 0.167),
        ("Brass", 0.16, 0.155),
        ("Ivory", 0.167, 0.143),
    ]:
        s.rod(m, (x, y - 0.02, z + 0.23), (x, y - b, z + 0.23), r, 24)
    for j in range(19):
        t = j * pi / 12 - pi * 0.75
        s.rod(
            "Ink",
            (x + 0.111 * sin(t), y - 0.17, z + 0.23 + 0.111 * cos(t)),
            (x + 0.131 * sin(t), y - 0.17, z + 0.23 + 0.131 * cos(t)),
            0.006,
            5,
        )
    s.rod("Russet", (x, y - 0.18, z + 0.23), (x + 0.069, y - 0.18, z + 0.32), 0.009, 6)
    s.rod("Brass", (x, y - 0.15, z + 0.23), (x, y - 0.183, z + 0.23), 0.019)
    s.turned(
        "Nickel",
        x,
        y,
        [(z + 0.442, 0.059), (z + 0.461, 0.144), (z + 0.55, 0.262), (z + 0.568, 0.263)],
        20,
    )
    for a, b in ((-0.09, 0), (0.08, -0.075), (0.08, 0.069)):
        s.oval("Citrus", x + a, y + b, z + 0.604, 0.073, 0.073, 0.068, 10)


def grocer(s, z):
    p = s.plan
    with s.along((0.24, 0), (0.24, 1)):
        cabinet(s, 5.144, -0.578, z, 5.427, 1.076, 0.498, "Pine", 9)
        s.select("ProduceShelves")
        s.box("Oak", 5.144, -0.327, z + 0.769, 5.431, 0.552, 0.548)
        for i in range(6):
            a = 5.144 + (i - 2.5) * 0.884
            hues = ["Citrus", "Berry", "Leaf", "Ochre", "Red", "Plum"]
            for j in range(2):
                fruit_box(
                    s, a, -0.861 + 0.537 * j, z + 0.5 + 0.546 * j, hues[(i + 3 * j) % 6]
                )
        s.select("ProduceShelves")
        s.box("Mahogany", 5.144, -0.137, z + 1.849, 5.489, 0.257, 0.069)
        for j in range(8):
            plant(s, 2.788 + j * 0.67, -0.143, z + 1.884, 0.49 + j % 3 * 0.09)
        s.select("ProduceShelves")
        s.box("Pine", 5.14, -0.066, z + 2.792, 4.895, 0.11, 0.532)
        s.sign(
            "ORCHARD    /    GARDEN    /    FIELD",
            5.14,
            -0.129,
            z + 2.805,
            4.367,
            0.176,
            "Ivory",
            "Market",
        )
    with s.along((p.stair_x - 0.06, 8.5), (p.stair_x - 0.06, 7.5)):
        cabinet(s, 3.614, -0.921, z, 3.258, 0.714, 0.922, "Olive", 5)
        scales(s, 4.44, -0.946, z + 0.922)
        fruit_box(s, 2.712, -0.956, z + 0.922, "Berry")
        for j in range(3):
            s.select("Pantry")
            s.box("Oak", 3.433, -0.131, z + 1.212 + 0.39 * j, 4.11, 0.236, 0.043)
            for k in range(15):
                tin(
                    s,
                    1.714 + k * 0.245,
                    -0.145,
                    z + 1.235 + 0.39 * j,
                    ("Pine", "Red", "Ochre", "Velvet")[((k // 3) + 2 * j) % 4],
                    0.209,
                )
    plant(s, 0.934, 8.234, z, 1.233)


def pantry(s, z):
    # All geometry and patterns remain local. These materials only occur on
    # goods inside the shop, so they never need to be part of a distant model.
    MATERIALS.update(
        {
            "Butter": ("ffcf78", 0.73, 0, "stone"),
            "Crust": ("c87c35", 0.75, 0, "stone"),
            "Rye": ("ae5e2e", 0.72, 0, "stone"),
            "Berry": ("b63623", 0.44, 0, "stone"),
            "Citrus": ("f59e1d", 0.52, 0, "stone"),
        }
    )
    if s.plan.lot["shop"] == "Bakery":
        bakery(s, z)
    else:
        grocer(s, z)
