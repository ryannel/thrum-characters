"""A separate shared street kit. None of these pieces belong to a dwelling."""

from math import cos, sin, pi
from random import Random


def lamp(s, x, y):
    s.select("Lanterns")
    for low, high, r in [
        (0, 0.12, 0.19),
        (0.12, 0.22, 0.16),
        (0.22, 0.82, 0.133),
        (0.82, 1, 0.115),
        (0.91, 0.97, 0.16),
        (1, 1.08, 0.116),
        (1.08, 3.7, 0.068),
        (3.36, 3.45, 0.094),
        (3.68, 3.84, 0.113),
        (3.84, 3.93, 0.132),
        (3.93, 4, 0.214),
        (4.62, 4.68, 0.342),
        (4.82, 4.94, 0.054),
    ]:
        s.rod("Iron", (x, y, low), (x, y, high), r)
    for a in range(8):
        u, v = cos(a * pi / 4), sin(a * pi / 4)
        s.rod(
            "Iron",
            (x + 0.14 * u, y + 0.14 * v, 0.265),
            (x + 0.14 * u, y + 0.14 * v, 0.81),
            0.014,
            6,
        )
    for r0, r1, h0, h1, mat in [
        (0.18, 0.29, 4, 4.62, "Paper"),
        (0.34, 0.04, 4.678, 4.85, "Iron"),
    ]:
        corners = [
            (x + r * cos(a * pi / 3), y + r * sin(a * pi / 3), h)
            for r, h in [(r0, h0), (r1, h1)]
            for a in range(6)
        ]
        s.mesh(
            mat, corners, [(a, (a + 1) % 6, (a + 1) % 6 + 6, a + 6) for a in range(6)]
        )
        if mat == "Paper":
            for a in range(6):
                s.rod("Iron", corners[a], corners[a + 6], 0.021, 6)


def lamp_offset(count):
    """Leave a walking strip outside the longest flight and keep the base on the kerb."""
    landing = 0.833 + 0.236 * (count - 1) + 0.026
    return round(min(3.094, max(2.61, landing + 1.085)), 3)


def street(s, length):
    s.level = "Public"
    s.select("Highway")
    s.block("Road", 0, length, -11, -3.3, -0.24, -0.125)
    s.block("Ink", 0, length, -3.3, 0, -0.18, -0.019)
    s.select("Pavement", 0.006)
    rnd = Random(7123)
    for i in range(5):
        row = -0.62 * i
        x = 0
        while x < length - 0.01:
            end = x + rnd.uniform(0.79, 1.21) if x or i % 2 else 0.6
            if end > length - 0.37:
                end = length
            s.block(
                "Paving",
                x + 0.003,
                end - 0.003,
                row - 0.617,
                row - 0.003,
                -0.04,
                rnd.uniform(0, 0.002),
            )
            x = end
    n = round(length * 0.91)
    for i in range(n):
        s.block(
            "Mortar",
            length * i / n + 0.004,
            length * (i + 1) / n - 0.004,
            -3.305,
            -3.10,
            -0.18,
            0.009,
        )
    s.select("Gutter")
    n = round(length / 0.31)
    for i in range(n):
        s.block(
            "Lead",
            length * i / n + 0.003,
            length * (i + 1) / n - 0.003,
            -3.6,
            -3.31,
            -0.15,
            -0.113,
        )
    for j in range(round(length / 14)):
        x = (j + 0.50) * length / round(length / 14)
        lamp(s, x, -s.plan.lot.get("lamp_offset", 2.61))
        s.select("Gutter")
        x += 1.36
        s.box("Shadow", x, -3.48, -0.112, 0.78, 0.393, 0.02)
        for k in range(-5, 6):
            s.box("Iron", x + 0.068 * k, -3.48, -0.097, 0.031, 0.376, 0.02)
