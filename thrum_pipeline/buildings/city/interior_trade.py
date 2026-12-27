"""Street-level fit-outs for a shared shop entrance with an enclosed stair lobby.

Depths along the left wall are local negative Y. On the right wall the same
joinery is reversed to face the centre aisle. Leave the first two metres and
the back-right doorway clear for circulation.
"""

from math import pi, sin, cos
from random import Random

from .interior_fit import pendant, table, chair, framed, plant


def drum(s, material, x, y, z, r, h, n=14):
    s.rod(material, (x, y, z), (x, y, z + h), r, n)


def tin(s, x, y, z, colour, h=0.24):
    s.select("TeaCaddies")
    drum(s, colour, x, y, z, 0.082, h, 10)
    for dz in (0.008, h - 0.02):
        drum(s, "Brass", x, y, z + dz, 0.085, 0.014, 10)
    drum(s, "Brass", x, y, z + h, 0.022, 0.018, 8)
    s.box("Linen", x, y - 0.08, z + h * 0.58, 0.078, 0.008, 0.065)
    s.box("Gold", x, y - 0.086, z + h * 0.58, 0.046, 0.006, 0.013)


def cup(s, x, y, z, colour="Tile"):
    s.select("Crockery")
    s.turned(colour, x, y, [(z, 0.063), (z + 0.006, 0.081), (z + 0.012, 0.082)], 16)
    s.turned(
        colour, x, y, [(z + 0.012, 0.028), (z + 0.026, 0.036), (z + 0.082, 0.051)], 16
    )
    drum(s, "Gold", x, y, z + 0.082, 0.052, 0.003, 16)
    drum(s, "Mahogany", x, y, z + 0.085, 0.046, 0.002, 16)
    last = (x + 0.039, y, z + 0.025)
    for i in range(1, 8):
        t = i / 7 * pi
        next_pt = (x + 0.04 + 0.034 * sin(t), y, z + 0.048 - 0.023 * cos(t))
        s.rod(colour, last, next_pt, 0.006, 6)
        last = next_pt


def cabinet(s, x, y, z, width, depth, height, paint, sections, cap="Oak"):
    """Panelled joinery with a receding kick and upper edge at z + height."""
    s.select("Joinery", 0.002)
    s.box("Ink", x, y, z + 0.05, width - 0.045, depth - 0.068, 0.10)
    s.box(paint, x, y, z + height * 0.5 + 0.016, width, depth, height - 0.122)
    s.box(cap, x, y, z + height - 0.022, width + 0.065, depth + 0.051, 0.044)
    edge = y - depth * 0.5
    for v in (0.125, height - 0.13):
        s.box(paint, x, edge - 0.021, z + v, width, 0.04, 0.074)
        s.box("Brass", x, edge - 0.042, z + v + 0.037, width - 0.046, 0.008, 0.011)
    span = (width - 0.072) / sections
    for i in range(sections):
        u = x + (i - (sections - 1) * 0.5) * span
        s.box(
            paint, u, edge - 0.018, z + height * 0.5, span - 0.083, 0.03, height - 0.364
        )
        s.oval("Brass", u, edge - 0.046, z + height - 0.241, 0.024, 0.021, 0.024, 8)
    for i in range(sections + 1):
        s.box(
            paint,
            x + (i - sections * 0.5) * span,
            edge - 0.024,
            z + height * 0.5,
            0.062,
            0.047,
            height - 0.316,
        )


def coffee_machine(s, x, y, z):
    s.select("CoffeeMachine", 0.005)
    s.box("Mahogany", x, y, z + 0.042, 0.696, 0.382, 0.084)
    s.box("Brass", x, y + 0.115, z + 0.302, 0.626, 0.174, 0.482)
    s.box("Zinc", x, y, z + 0.516, 0.7, 0.4, 0.18)
    s.box("Marine", x, y - 0.2, z + 0.522, 0.633, 0.032, 0.144)
    s.box("Brass", x, y, z + 0.63, 0.748, 0.416, 0.072)
    s.box("Zinc", x, y - 0.062, z + 0.091, 0.605, 0.277, 0.021)
    s.select("MachineDetails")
    for j in range(18):
        s.box("Ink", x + (j - 8.5) * 0.032, y - 0.075, z + 0.104, 0.008, 0.231, 0.009)
    for a in (-1, 1):
        u = x + 0.145 * a
        s.select("MachineDetails")
        drum(s, "Brass", u, y - 0.086, z + 0.348, 0.075, 0.111)
        s.rod(
            "Ink",
            (u, y - 0.111, z + 0.395),
            (u + a * 0.06, y - 0.315, z + 0.397),
            0.022,
            10,
        )
        s.rod("Ivory", (u, y - 0.223, z + 0.529), (u, y - 0.249, z + 0.529), 0.05, 16)
        s.rod(
            "Ink",
            (u, y - 0.25, z + 0.529),
            (u + 0.018 * a, y - 0.25, z + 0.557),
            0.006,
            6,
        )
        cup(s, u, y - 0.088, z + 0.11)
    for t in (0, -0.211, 0.211):
        cup(s, x + t, y, z + 0.666)


def tea(s, z):
    p = s.plan
    s.select("Banquette", 0.009)
    s.box("Mahogany", 0.493, 5.016, z + 0.218, 0.496, 5.721, 0.436)
    s.box("Mahogany", 0.316, 5.016, z + 0.714, 0.089, 5.722, 0.995)
    s.box("Brass", 0.353, 5.016, z + 1.228, 0.134, 5.763, 0.052)
    for j in range(9):
        v = 5.016 + (j - 4) * 0.625
        s.box("Forest", 0.405, v, z + 0.82, 0.126, 0.616, 0.742)
        s.box("Forest", 0.576, v, z + 0.468, 0.41, 0.616, 0.104)
        for h in (0.745, 0.997):
            s.oval("Gold", 0.476, v, z + h, 0.01, 0.024, 0.024, 8)
    for i, y in enumerate((3.109, 5.015, 6.927)):
        u = 1.114
        s.select("BistroTables")
        s.turned(
            "Iron",
            u,
            y,
            [
                (z, 0.261),
                (z + 0.051, 0.261),
                (z + 0.111, 0.053),
                (z + 0.664, 0.039),
                (z + 0.722, 0.182),
            ],
        )
        drum(s, "Brass", u, y, z + 0.715, 0.373, 0.046, 24)
        drum(s, "Tile", u, y, z + 0.761, 0.363, 0.018, 24)
        with s.along((1.696, y), (1.696, y + 1)):
            chair(s, 0, 0, z, 1, "Velvet")
        for a in (-0.208, 0.208):
            cup(s, u + a, y, z + 0.779)
        plant(s, u, y + 0.145, z + 0.779, 0.411)
        with s.along((0.24, 0), (0.24, 1)):
            framed(
                s, y, -0.027, z + 2.015, 1.14, 1.048, ("Velvet", "Ochre", "Marine")[i]
            )
    with s.along((p.stair_x - 0.06, 8.5), (p.stair_x - 0.06, 7.5)):
        cabinet(s, 3.54, -1.035, z, 3.96, 0.575, 1.015, "Pine", 6, "Mahogany")
        coffee_machine(s, 3.16, -1.025, z + 1.015)
        for i, col in enumerate(("Ochre", "Claret", "Felt", "Olive", "Rug")):
            tin(s, 4.104 + i * 0.212, -1.14, z + 1.016, col, 0.29)
        for i in range(3):
            cup(s, 2.218 - i * 0.206, -1.115, z + 1.016)
        cabinet(s, 3.492, -0.179, z, 4.75, 0.302, 0.946, "Pine", 6)
        rng = Random(p.id)
        for j in range(3):
            h = z + 1.391 + j * 0.387
            s.select("WallShelves", 0.003)
            s.box("Oak", 3.514, -0.134, h, 4.636, 0.218, 0.048)
            for k in range(20):
                tin(
                    s,
                    1.415 + k * 0.22,
                    -0.142,
                    h + 0.026,
                    rng.choice(("Oxide", "Olive", "Felt", "Plum", "Navy")),
                    0.231 + j * 0.024,
                )
        s.select("Menu")
        s.box("Mahogany", 3.56, -0.054, z + 2.777, 3.118, 0.086, 0.71)
        s.box("Pine", 3.56, -0.104, z + 2.777, 3.021, 0.042, 0.601)
        s.sign(
            "TEA    /    COFFEE    /    CAKES",
            3.56,
            -0.128,
            z + 2.794,
            2.757,
            0.144,
            "Ivory",
            "MenuType",
        )
    plant(s, 1.07, 8.141, z, 1.125)


def workroom(s, z):
    p = s.plan
    d = p.depth
    with s.along((0.24, 0), (0.24, 1)):
        cabinet(
            s,
            d + p.extra * 0.5,
            -0.31,
            z,
            p.extra - 0.82,
            0.572,
            0.916,
            p.lot["paint"],
            4,
        )
        u = d + p.extra * 0.5
        h = z + 0.916
        if p.side_lobby:
            from .interior_groom import laundry

            laundry(s, u, h)
        elif p.lot["shop"] == "Bakery":
            from .interior_food import bakehouse

            bakehouse(s, u, h)
        elif p.lot["shop"] == "Produce":
            from .interior_food import fruit_box

            fruit_box(s, u - 0.453, -0.313, h, "Leaf")
            fruit_box(s, u + 0.453, -0.313, h, "Citrus")
        elif p.lot["shop"] == "Draper":
            from .interior_wares import sewing

            sewing(s, u, -0.318, h)
        elif p.lot["shop"] == "General":
            from .interior_wares import textiles

            for j in range(3):
                textiles(s, u + (j - 1) * 0.551, -0.346, h, 0.44, j + 2)
        else:
            coffee_machine(s, u, -0.28, h)
    table(s, p.elbow - 0.953, d + p.extra * 0.54, z, 0.878, min(1.97, p.extra - 1.25))
    if p.lot["shop"] == "Bakery":
        from .interior_food import bread

        for j in range(3):
            bread(
                s,
                p.elbow - 0.96,
                d + p.extra * 0.54 + (j - 1) * 0.333,
                z + 0.797,
                j % 2,
            )
        return
    for j in range(3):
        tin(
            s,
            p.elbow - 1.14,
            d + p.extra * 0.54 + (j - 1) * 0.343,
            z + 0.76,
            ("Pine", "Red", "Marine")[j],
        )


def furnish_shop(s, z, top):
    p = s.plan
    if p.side_lobby:
        from .interior_groom import barber

        barber(s, z)
    elif p.lot["shop"] == "Tea":
        tea(s, z)
    elif p.lot["shop"] in ("Produce", "Bakery"):
        from .interior_food import pantry

        pantry(s, z)
    elif p.lot["shop"] == "Draper":
        from .interior_wares import draper

        draper(s, z)
    elif p.lot["shop"] == "General":
        from .interior_wares import dry_goods

        dry_goods(s, z)
    else:
        raise ValueError("Missing trade")
    for y in (1.45, 3.653, 5.902, 7.843):
        pendant(s, p.stair_x * 0.509, y, top, z + 2.783, 81)
    if p.side_lobby:
        with s.along((p.w - 0.22, 2.15), (p.stair_x, 2.15)):
            framed(s, 1.129, -0.025, z + 1.675, 1.287, 0.856, "Rug")
    else:
        with s.along((p.stair_x + 0.06, 0), (p.stair_x + 0.06, 1)):
            framed(s, 3.179, -0.026, z + 1.605, 1.157, 0.914, "Rug")
