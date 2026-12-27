"""Deep-window shop. Cutting stations face the wall, leaving a continuous aisle."""

from math import cos, sin, pi
from .interior_trade import cabinet, drum
from .interior_fit import plant, framed


def tonics(s, x, y, z, number):
    s.select("Tonics")
    for j in range(number):
        u = x + (j - (number - 1) / 2) * 0.109
        h = z + (0.177, 0.132, 0.156)[j % 3]
        hue = ("Pine", "Russet", "Marine", "Linen")[j % 4]
        s.turned(
            hue,
            u,
            y,
            [(z, 0.044), (h, 0.044), (h + 0.025, 0.018), (h + 0.046, 0.016)],
            10,
        )
        drum(s, "Gold", u, y, h + 0.046, 0.02, 0.025, 10)
        s.box("Ivory", u, y - 0.042, (h + z) * 0.5, 0.052, 0.009, 0.071)
        s.box("Forest", u, y - 0.048, (h + z) * 0.5, 0.034, 0.006, 0.021)


def barber_chair(s, x, y, z):
    """The cut side faces the mirror at +Y. Separate nickel hardware from leather."""
    s.select("ChairLift")
    s.turned(
        "Iron",
        x,
        y,
        [
            (z, 0.382),
            (z + 0.026, 0.401),
            (z + 0.052, 0.389),
            (z + 0.101, 0.254),
            (z + 0.112, 0.19),
        ],
        24,
    )
    drum(s, "Nickel", x, y, z + 0.046, 0.393, 0.012, 24)
    s.turned(
        "Nickel",
        x,
        y,
        [
            (z + 0.111, 0.186),
            (z + 0.167, 0.15),
            (z + 0.212, 0.095),
            (z + 0.495, 0.095),
            (z + 0.534, 0.197),
        ],
        18,
    )
    drum(s, "Iron", x, y, z + 0.212, 0.117, 0.123)
    drum(s, "Brass", x, y, z + 0.33, 0.122, 0.019)
    s.select("ChairLeather", 0.022)
    s.box("Oxblood", x, y, z + 0.628, 0.621, 0.656, 0.189)
    s.box("Velvet", x, y + 0.018, z + 0.709, 0.62, 0.635, 0.066)
    s.box("Oxblood", x, y - 0.303, z + 1.018, 0.612, 0.14, 0.651)
    s.box("Velvet", x, y - 0.231, z + 1.034, 0.565, 0.046, 0.547)
    s.box("Oxblood", x, y - 0.324, z + 1.494, 0.335, 0.15, 0.16)
    s.box("Oxblood", x, y + 0.32, z + 0.487, 0.46, 0.146, 0.271)
    s.select("ChairFrame")
    for side in (-1, 1):
        a = x + side * 0.338
        s.rod("Nickel", (a, y - 0.292, z + 0.55), (a, y - 0.292, z + 0.969), 0.032)
        s.rod("Nickel", (a, y + 0.237, z + 0.535), (a, y + 0.237, z + 0.969), 0.032)
        s.rod("Brass", (a, y + 0.237, z + 0.574), (a, y - 0.286, z + 0.574), 0.022)
        s.rod(
            "Nickel",
            (x + 0.14 * side, y + 0.276, z + 0.545),
            (x + 0.14 * side, y + 0.556, z + 0.209),
            0.021,
        )
        s.rod(
            "Nickel",
            (x + 0.077 * side, y - 0.306, z + 1.251),
            (x + 0.077 * side, y - 0.32, z + 1.428),
            0.017,
        )
        s.box("Nickel", a, y, z + 0.943, 0.122, 0.664, 0.068)
        for k in range(3):
            s.rod(
                "Gold",
                (x + side * 0.124, y - 0.219, z + 0.88 + k * 0.159),
                (x + side * 0.124, y - 0.198, z + 0.88 + k * 0.159),
                0.016,
                10,
            )
    s.box("Nickel", x, y + 0.573, z + 0.196, 0.458, 0.193, 0.038)
    for k in range(9):
        s.box("Ink", x + (k - 4) * 0.044, y + 0.571, z + 0.218, 0.024, 0.153, 0.011)
    s.select("ChairLeather", 0.022)
    for side in (-1, 1):
        s.box("Oxblood", x + side * 0.338, y, z + 0.992, 0.135, 0.676, 0.082)


def mirror(s, x, z):
    s.select("ShavingMirror")
    for i, (mat, r) in enumerate(
        [("Mahogany", 0.573), ("Brass", 0.521), ("Ink", 0.485), ("Silvered", 0.467)]
    ):
        points = [(x - r, z + 0.936), (x + r, z + 0.936)]
        points += [
            (x + r * cos(k * pi / 24), z + 1.885 + r * sin(k * pi / 24))
            for k in range(25)
        ]
        y = -0.086 - 0.021 * i
        s.prism(mat, points, y - 0.028, y)
    for a in (x - 0.72, x + 0.72):
        s.box("Mahogany", a, -0.069, z + 1.558, 0.139, 0.104, 1.223)
        for level in range(4):
            h = z + 1.231 + level * 0.24
            s.rod("Brass", (a, -0.118, h), (a, -0.201, h), 0.043)
            s.oval("Light", a, -0.223, h, 0.069, 0.069, 0.071, 12)
        s.light(a, -0.314, z + 1.513, 8, 0.21)


def barber(s, z):
    p = s.plan
    s.select("Mosaic")
    # Two cutting bays and a third at the back. A central runner stays open to the stairs.
    s.box("Ink", 2.01, 5.313, z + 0.004, 3.407, 6.212, 0.008)
    for i in range(11):
        for j in range(20):
            x = 2.01 + (i - 5) * 0.298
            y = 5.313 + (j - 9.5) * 0.305
            s.box(
                "Limestone" if (i + j) % 2 else "Ivory",
                x,
                y,
                z + 0.009,
                0.295,
                0.302,
                0.008,
            )
            if i and j:
                u, v = x - 0.149, y - 0.1525
                s.mesh(
                    "Ink",
                    [
                        (u - 0.063, v, z + 0.014),
                        (u, v - 0.063, z + 0.014),
                        (u + 0.063, v, z + 0.014),
                        (u, v + 0.063, z + 0.014),
                    ],
                    [(0, 1, 2, 3)],
                )
    z += 0.014
    with s.along((0.24, 0), (0.24, 1)):
        cabinet(s, 5.275, -0.29, z, 5.68, 0.512, 0.94, "Marine", 9, "Mahogany")
        for u in (3.456, 5.275, 7.094):
            mirror(s, u, z)
            tonics(s, u + 0.371, -0.265, z + 0.94, 4)
            s.select("Towels", 0.007)
            for i in range(3):
                s.box(
                    "Linen",
                    u - 0.36,
                    -0.339,
                    z + 0.972 + i * 0.063,
                    0.322,
                    0.232,
                    0.064,
                )
                s.box(
                    "Marine",
                    u - 0.281,
                    -0.456,
                    z + 0.972 + i * 0.063,
                    0.023,
                    0.005,
                    0.056,
                )
            barber_chair(s, u, -1.558, z)
    with s.along((p.stair_x - 0.06, 8.5), (p.stair_x - 0.06, 7.5)):
        s.select("WaitingBench", 0.015)
        s.box("Mahogany", 2.827, -0.23, z + 0.221, 2.117, 0.426, 0.442)
        s.box("Forest", 2.827, -0.259, z + 0.471, 2.184, 0.502, 0.123)
        s.box("Forest", 2.827, -0.068, z + 0.893, 2.184, 0.122, 0.796)
        framed(s, 2.827, -0.019, z + 1.994, 1.52, 0.864, "Rug")
        plant(s, 1.222, -0.433, z, 1.06)
    with s.along((p.shop_entry - 0.75, 2.016), (0.32, 2.016)):
        framed(s, (p.shop_entry - 1.143) / 2, -0.032, z + 1.822, 1.554, 1.462, "Rug")
    s.select("BarberType")
    span = min(p.stair_x - 2.036, 2.514)
    centre = (p.stair_x - 1.128) * 0.5
    s.box("Mahogany", centre, 8.604, z + 1.906, span, 0.067, 0.67)
    s.box("Marine", centre, 8.554, z + 1.906, span - 0.061, 0.046, 0.611)
    s.sign(
        "CUT   &   SHAVE",
        centre,
        8.523,
        z + 1.914,
        span - 0.284,
        0.175,
        "Ivory",
        "BarberMark",
    )


def laundry(s, x, z):
    s.select("LinenPress")
    for i in (-1, 1):
        a = x + 0.508 * i
        for j in range(4):
            s.box("Linen", a, -0.295, z + 0.046 + j * 0.092, 0.521, 0.401, 0.091)
            s.box(
                "Claret", a + 0.155, -0.498, z + 0.046 + j * 0.092, 0.022, 0.008, 0.077
            )
    tonics(s, x, -0.242, z, 4)
    s.select("TowelRack")
    for j in range(2):
        a = x + 0.862 * (j - 0.5)
        for u in (a - 0.36, a + 0.36):
            s.rod("Nickel", (u, -0.024, z + 0.889), (u, -0.18, z + 0.889), 0.017)
        s.rod(
            "Brass", (a - 0.391, -0.18, z + 0.889), (a + 0.391, -0.18, z + 0.889), 0.021
        )
        s.box("Linen", a, -0.184, z + 0.717, 0.597, 0.051, 0.385)
        for h in (0.56, 0.592):
            s.box("Marine", a, -0.211, z + h, 0.596, 0.008, 0.018)
