"""Retail joinery for haberdashery and dry goods. The staff workbench reuses the kits."""

from math import cos, sin, pi
from random import Random
from .interior_trade import cabinet, drum, tin
from .interior_fit import rug, case, plant


CLOTH = ("Rug", "Navy", "Felt", "Linen", "Sage", "Ochre", "Forest", "Velvet", "Ivory")


def thread(s, x, y, z, hue):
    s.select("Bobbins")
    drum(s, "Mahogany", x, y, z, 0.037, 0.106, 10)
    drum(s, hue, x, y, z + 0.009, 0.05, 0.09, 12)
    for h in (0, 0.102):
        drum(s, "Oak", x, y, z + h, 0.057, 0.009, 12)


def textiles(s, x, y, z, width, n=5):
    """Folded stock, alternating the direction of the open fold."""
    rng = Random(f"{x:.3f}{y:.3f}{z:.3f}")
    s.select("FoldedLinen", 0.008)
    for i in range(n):
        u = x + rng.uniform(-0.011, 0.011)
        v = y + rng.uniform(-0.008, 0.008)
        h = z + 0.038 + 0.076 * i
        hue = rng.choice(CLOTH)
        s.box(hue, u, v, h, width, 0.317, 0.076)
        for a in (-1, 1):
            s.box(
                "Linen",
                u + a * (width * 0.5 - 0.071),
                v - 0.159,
                h,
                0.024,
                0.006,
                0.066,
            )
        s.box("Shadow", u, v - 0.16, h, 0.81 * width, 0.004, 0.006)


def sewing(s, x, y, z):
    """A treadle-style machine with separate bed, needle and handwheel."""
    s.select("Stitcher", 0.009)
    s.box("Mahogany", x, y, z + 0.034, 0.66, 0.348, 0.068)
    s.box("Ink", x, y, z + 0.075, 0.615, 0.318, 0.041)
    s.box("Gold", x, y, z + 0.098, 0.56, 0.272, 0.011)
    s.box("Iron", x, y, z + 0.106, 0.527, 0.257, 0.012)
    s.box("Nickel", x - 0.188, y, z + 0.117, 0.129, 0.124, 0.013)
    s.turned(
        "Iron",
        x + 0.158,
        y,
        [
            (z + 0.111, 0.099),
            (z + 0.147, 0.084),
            (z + 0.212, 0.061),
            (z + 0.329, 0.074),
            (z + 0.369, 0.088),
        ],
        18,
    )
    s.box("Iron", x - 0.008, y, z + 0.367, 0.478, 0.144, 0.102)
    s.box("Iron", x - 0.188, y, z + 0.311, 0.118, 0.145, 0.167)
    s.select("SewingDetails")
    s.box("Brass", x - 0.022, y - 0.073, z + 0.385, 0.366, 0.007, 0.008)
    for u in (-0.084, -0.046, -0.008):
        s.rod(
            "Gold",
            (x + u, y - 0.069, z + 0.353),
            (x + u, y - 0.08, z + 0.353),
            0.012,
            8,
        )
    drum(s, "Nickel", x - 0.187, y, z + 0.127, 0.008, 0.155)
    s.box("Nickel", x - 0.195, y - 0.013, z + 0.126, 0.034, 0.057, 0.009)
    drum(s, "Gold", x + 0.062, y, z + 0.402, 0.009, 0.101)
    thread(s, x + 0.062, y, z + 0.422, "Rug")
    s.select("SewingDetails")
    s.rod("Nickel", (x + 0.175, y, z + 0.365), (x + 0.344, y, z + 0.365), 0.025)

    def wheel(t):
        return x + 0.312, y + 0.118 * sin(t), z + 0.365 + 0.118 * cos(t)

    for i in range(24):
        start = wheel(pi * i / 12)
        s.rod("Iron", start, wheel(pi * (i + 1) / 12), 0.013, 8)
        if i % 4 == 0:
            s.rod("Brass", (x + 0.312, y, z + 0.365), start, 0.008, 6)
    for j in range(3):
        thread(s, x - 0.536 + j * 0.036, y - 0.14 + j * 0.134, z, CLOTH[2 + j])


def draper(s, z):
    p = s.plan
    rng = Random(p.id)
    rug(s, (p.stair_x + 0.27) / 2, 5.235, z, p.stair_x - 1.812, 5.728, "Felt")
    with s.along((0.24, 0), (0.24, 1)):
        cabinet(s, 5.154, -0.292, z, 5.614, 0.476, 0.637, "Marine", 8, "Mahogany")
        s.select("ClothRack")
        s.box("Oak", 5.154, -0.077, z + 1.543, 5.543, 0.129, 1.763)
        for u in (2.366, 4.228, 6.081, 7.943):
            s.box("Mahogany", u, -0.328, z + 1.603, 0.078, 0.515, 2.067)
        s.box("Mahogany", 5.154, -0.32, z + 2.656, 5.771, 0.559, 0.086)
        for k in range(3):
            mid = 3.302 + k * 1.854
            s.select("ClothRack")
            s.box("Mahogany", mid, -0.325, z + 2.044, 1.879, 0.489, 0.073)
            for i in range(8):
                x = mid + (i - 3.5) * 0.216
                h = rng.uniform(1.132, 1.261)
                s.select("FabricRolls")
                drum(s, rng.choice(CLOTH), x, -0.309, z + 0.642, 0.102, h, 14)
                drum(s, "Boards", x, -0.309, z + 0.642 + h, 0.056, 0.06, 10)
                drum(s, "Shadow", x, -0.309, z + 0.704 + h, 0.039, 0.003, 10)
                for dh in (0.158, h - 0.182):
                    drum(s, "Linen", x, -0.309, z + 0.642 + dh, 0.105, 0.061, 14)
                s.box("Ivory", x, -0.416, z + 0.642 + h - 0.163, 0.113, 0.011, 0.078)
                s.box("Gold", x, -0.424, z + 0.642 + h - 0.163, 0.061, 0.006, 0.022)
            for i in (-1, 0, 1):
                textiles(s, mid + i * 0.56, -0.347, z + 2.083, 0.487, 4 + (i + k) % 3)
        s.select("ClothRack")
        s.rod("Brass", (2.29, -0.473, z + 2.289), (8.012, -0.473, z + 2.289), 0.012)
    with s.along((p.stair_x - 0.06, 8.5), (p.stair_x - 0.06, 7.5)):
        cabinet(s, 3.519, -1.013, z, 3.522, 0.829, 0.919, "Plum", 5)
        sewing(s, 3.616, -1.038, z + 0.919)
        for a, n in ((2.315, 3), (4.857, 5)):
            textiles(s, a, -1.142, z + 0.919, 0.556, n)
        s.select("Notions")
        s.box("Oak", 3.41, -0.059, z + 1.85, 4.142, 0.092, 2.102)
        s.box("Forest", 3.41, -0.106, z + 1.85, 4.072, 0.053, 2.024)
        s.sign(
            "RIBBONS    &    THREAD",
            3.41,
            -0.142,
            z + 2.571,
            3.677,
            0.161,
            "Ivory",
            "Haberdashery",
        )
        for j in range(4):
            h = z + 1.246 + j * 0.24
            s.select("Notions")
            s.box("Mahogany", 3.41, -0.181, h, 3.796, 0.19, 0.037)
            for k in range(23):
                thread(
                    s,
                    1.739 + k * 0.152,
                    -0.202,
                    h + 0.019,
                    CLOTH[(k // 3 + j * 2) % len(CLOTH)],
                )
    plant(s, 1.158, 8.184, z, 1.342)


def register(s, x, y, z):
    s.select("CashDrawer", 0.004)
    s.box("Mahogany", x, y, z + 0.078, 0.577, 0.378, 0.156)
    s.box("Forest", x, y - 0.188, z + 0.08, 0.526, 0.035, 0.109)
    s.box("Brass", x, y - 0.217, z + 0.082, 0.128, 0.03, 0.036)
    s.box("Brass", x, y + 0.068, z + 0.266, 0.528, 0.232, 0.236)
    s.box("Pine", x, y + 0.099, z + 0.378, 0.461, 0.144, 0.095)
    s.box("Ink", x, y - 0.02, z + 0.391, 0.299, 0.13, 0.117)
    s.rod(
        "Brass",
        (x + 0.23, y + 0.134, z + 0.32),
        (x + 0.326, y + 0.134, z + 0.32),
        0.046,
    )
    s.select("RegisterKeys")
    for j in range(3):
        for k in range(8):
            u = x + (k - 3.5) * 0.056
            v = y - 0.153 + j * 0.061
            h = 0.219 + j * 0.039
            drum(s, "Brass", u, v, z + 0.148, 0.01, h - 0.148, 7)
            drum(s, "Ivory" if j else "Iron", u, v, z + h, 0.022, 0.018, 8)
    for i in range(5):
        s.box("Cream", x + (i - 2) * 0.054, y - 0.086, z + 0.398, 0.033, 0.011, 0.058)


def dry_goods(s, z):
    p = s.plan
    with s.along((0.24, 0), (0.24, 1)):
        for k in (3.316, 5.164, 7.012):
            case(s, k, -0.23, z, 1.79, 7, "boxes", "Forest")
        # A low step holds soap wrapped in a printed band.
        cabinet(s, 5.166, -0.686, z, 5.47, 0.417, 0.542, "Forest", 8)
        for i in range(10):
            x = 2.673 + 0.553 * i
            for j in range(3):
                s.select("Soaps", 0.005)
                u = x + 0.019 * (j % 2)
                h = z + 0.597 + j * 0.108
                s.box(CLOTH[(i * 3 + j // 2) % 8], u, -0.716, h, 0.367, 0.254, 0.103)
                s.box("Paper", u, -0.718, h, 0.115, 0.264, 0.107)
                s.box("Rug", u, -0.852, h, 0.071, 0.006, 0.036)
    with s.along((p.stair_x - 0.06, 8.5), (p.stair_x - 0.06, 7.5)):
        cabinet(s, 3.583, -1.002, z, 3.696, 0.719, 0.865, "Mahogany", 6)
        register(s, 3.963, -0.984, z + 0.865)
        for k in range(4):
            tin(s, 2.19 + k * 0.214, -1.143, z + 0.865, CLOTH[3 + k], 0.269)
        for row in range(3):
            h = z + 1.311 + row * 0.43
            s.select("WallShelves")
            s.box("Mahogany", 3.656, -0.148, h, 3.904, 0.269, 0.061)
            for k in range(16):
                tin(
                    s,
                    1.963 + k * 0.225,
                    -0.16,
                    h + 0.031,
                    CLOTH[(k // 4 + row) % len(CLOTH)],
                )
    plant(s, 1.102, 8.196, z, 1.422)
