"""Small removable fit-out, with locally seeded variation independent of the shell."""

from math import cos, sin, tau
from random import Random


def shelves(s):
    """Fit low bookcases between the inner piers without obstructing daylight."""
    rng = Random(231)
    s.side = "left"
    bays = sorted(s.spec["walls"]["left"], key=lambda a: a["center"])
    for i, opening in enumerate(bays):
        if opening["kind"] != "window" or i % 3 == 2:
            continue
        x = opening["center"]
        span = min(
            [1.98, 2 * (s.b - abs(x) - 0.54)]
            + [abs(x - a["center"]) - 0.56 for a in bays if a is not opening]
        )
        height = min(1.0, opening["sill"] - s.floor - 0.19)
        if span < 0.72 or height < 0.45:
            continue
        s.select(f"Studio.Shelf.{i}", 0.003)
        for t in (0, 0.5, 1):
            s.box(
                "Floor",
                x,
                0.70,
                s.floor + 0.04 + t * (height - 0.06),
                span - 0.08,
                0.405,
                0.04,
            )
        for u in (-1, 1):
            s.box(
                "Oak",
                x + u * (span - 0.04) / 2,
                0.70,
                s.floor + height / 2,
                0.04,
                0.405,
                height,
            )
        s.box("Boards", x, 0.485, s.floor + height / 2, span - 0.08, 0.018, height)
        s.select(f"Studio.Stock.{i}", 0.001)
        for level in range(2):
            z = s.floor + 0.06 + level * (height - 0.06) / 2
            u = x - span / 2 + 0.065
            while u < x + span / 2 - 0.155:
                w = rng.uniform(0.033, 0.092)
                h = min(rng.uniform(0.17, 0.33), (height - 0.06) * 0.5 - 0.065)
                y = rng.uniform(0.779, 0.854)
                cloth = rng.choice(["Teal", "Russet", "Navy", "Oak", "Ivory", "Boards"])
                s.box(cloth, u + w / 2, y - 0.108, z + h / 2, w, 0.216, h)
                for t in (0.15, 0.79):
                    s.box(
                        "Brass", u + w / 2, y + 0.001, z + h * t, w * 0.83, 0.003, 0.006
                    )
                u += w + rng.uniform(0.001, 0.009)
        for j in range(2):
            h = rng.uniform(0.18, 0.26)
            u = x + span * (0.21 - j * 0.4)
            s.box("Oak", u, 0.705, s.floor + height + h / 2, 0.3, 0.28, h)
            s.box("Floor", u, 0.705, s.floor + height + h, 0.32, 0.294, 0.022)
            s.box("Brass", u, 0.849, s.floor + height + h * 0.62, 0.102, 0.008, 0.036)
    s.side = None


def drafting(s):
    z = s.floor + 0.9055
    s.select("Studio.Drawings", 0.0005)
    for i in range(3):
        s.box(
            "Paper",
            -0.075 + i * 0.039,
            -0.52 + i * 0.085,
            z + 0.0015 + i * 0.003,
            0.67,
            0.5,
            0.003,
        )
    for y in (-0.116, -0.021, 0.073):
        s.rod("Paper", (-0.4, y, z + 0.04), (0.33, y, z + 0.04), 0.04, 20)
        s.rod("Russet", (-0.16, y, z + 0.04), (-0.142, y, z + 0.04), 0.042, 20)
    s.box("Floor", 0.13, -0.78, z + 0.011, 0.68, 0.035, 0.01)
    for i in range(26):
        s.box(
            "Iron",
            -0.188 + 0.025 * i,
            -0.788,
            z + 0.017,
            0.0018,
            0.012 if i % 5 else 0.02,
            0.001,
        )
    for i in range(3):
        s.rod(
            "Oxide",
            (0.30, -0.24 - 0.027 * i, z + 0.015),
            (0.39, -0.415 - 0.027 * i, z + 0.015),
            0.006,
            8,
        )
    s.select("Studio.Tools", 0.001)
    for x, y in [(-0.29, 0.58), (-0.08, 0.83)]:
        s.rod("Ivory", (x, y, z), (x, y, z + 0.195), 0.072, 24)
        s.rod("Oak", (x, y, z + 0.195), (x, y, z + 0.197), 0.064, 24)
        for i in range(9):
            t = i * tau / 9
            p = (x + 0.04 * cos(t), y + 0.04 * sin(t), z + 0.19)
            q = (x + 0.108 * cos(t), y + 0.108 * sin(t), z + 0.30 + 0.023 * (i % 4))
            s.rod("Floor", p, q, 0.006, 8)
            s.rod(
                "Brass",
                q,
                (q[0] + 0.008 * cos(t), q[1] + 0.008 * sin(t), q[2] + 0.025),
                0.008,
                8,
            )
    for i in range(4):
        s.box(
            "Navy" if i % 2 else "Oxide",
            0.27,
            0.67 + i * 0.012,
            z + 0.046 * i + 0.023,
            0.32,
            0.46,
            0.046,
        )
        s.box(
            "Paper", 0.27, 0.668 + i * 0.012, z + 0.046 * i + 0.023, 0.302, 0.461, 0.035
        )
    for sign in (-1, 1):
        s.select(f"Studio.Stool.{sign}", 0.003)
        x, y = sign * 0.93, sign * 0.59
        s.rod("Floor", (x, y, s.floor + 0.495), (x, y, s.floor + 0.555), 0.205, 28)
        for j in range(3):
            t = j * tau / 3
            s.rod(
                "Oak",
                (x + 0.19 * cos(t), y + 0.19 * sin(t), s.floor + 0.008),
                (x + 0.115 * cos(t), y + 0.115 * sin(t), s.floor + 0.5),
                0.03,
            )
