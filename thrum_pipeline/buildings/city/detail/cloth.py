"""Fitted upholstery with welded cushions, an edge welt and a gravity-draped throw."""

from math import sin, cos, pi, exp
from .finish import patch


def panel(u, v, q):
    """Two cut faces share a continuous seam. Compress the cloth more near the edge."""
    r = max(abs(u), abs(q))
    k = (1.0 + (0.74 * v * r) ** 2) ** -0.5
    return u * k, q * k


def cushion(
    s, mat, pos, size, seed, power=5, roll=0, tilt=0, twist=0, pillow=False, piped=False
):
    """Round a cubical surface in an Lp norm, then compress the fill near a seam."""
    x, y, z = pos
    w, d, h = size

    def point(u, v, q):
        t = (abs(u) ** power + abs(v) ** power + abs(q) ** power) ** (-1 / power)
        a, b, c = u * t, v * t, q * t
        if pillow:
            a, c = panel(u, v, q)
            # Face area runs down smoothly to a pinched sewn perimeter. Local
            # compression at the corners makes wrinkles run diagonally inward.
            b = max(0, (1 - a * a) * (1 - c * c)) ** 0.45 * (1 if v > 0 else -1)
            ripple = sin(21 * c + 3 * a + seed) * sin(9 * c - 3 * a + seed)
            b *= (
                1
                + 0.105 * ripple * abs(a) ** 4
                + 0.097 * sin(22 * a + 5 * b + seed) * abs(c) ** 5
            )
            for dx, dz in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                i, j = 1 - a * dx, 1 - c * dz
                curl = i - (0.86 + 0.25 * sin(seed + dx + dz)) * j
                b *= (
                    1
                    - 0.331 * exp(-107 * curl * curl - 2.7 * (i + j))
                    + 0.08 * sin(41 * curl + seed) * exp(-1.82 * (i + j))
                )
            b += (
                0.096 * sin(2 * a + seed)
                + 0.118 * a * c
                + 0.024 * sin(7 * a - 4 * c + seed)
            )
            a *= 0.913 + 0.124 * abs(c) ** 4
            c *= 0.93 + 0.126 * abs(a) ** 4
            c += 0.041 * sin(2.16 * a + seed) + 0.04 * max(0, -c) ** 3
        else:
            c *= 1 - 0.125 * exp(-3.85 * (a * a + b * b))
            b *= 1 - 0.082 * exp(-3.42 * (a * a + c * c))
            c += 0.014 * sin(a * 12 + seed) + 0.017 * sin(6 * a + 2 * b)
            b += 0.009 * sin(a * 8 + seed) + 0.017 * sin(16 * c + seed) * a**4
            a += 0.008 * sin(b * 14 + seed)
        i, j, k = a * w / 2, b * d / 2, c * h / 2
        j, k = j * cos(tilt) - k * sin(tilt), j * sin(tilt) + k * cos(tilt)
        i, k = i * cos(roll) - k * sin(roll), i * sin(roll) + k * cos(roll)
        return (
            x + i * cos(twist) - j * sin(twist),
            y + j * cos(twist) + i * sin(twist),
            z + k,
        )

    verts, faces, lookup, tex = [], [], {}, []
    printed = pillow and s.detail.textile and mat == "Plaid"

    def vert(v):
        if v not in lookup:
            lookup[v] = len(verts)
            local = [u / n for u in v]
            verts.append(point(*local))
            if printed:
                a, c = panel(*local)
                tex.append((0.5 + 0.493 * a, 0.5 + 0.493 * c))
        return lookup[v]

    n = 32 if pillow else 10
    for axis in range(3):
        for direction in (1, -1):

            def corner(u, v):
                q = (direction * n, u, v)
                return vert(q[-axis:] + q[:-axis])

            for i in range(-n, n, 2):
                for j in range(-n, n, 2):
                    f = (
                        corner(i, j),
                        corner(i + 2, j),
                        corner(i + 2, j + 2),
                        corner(i, j + 2),
                    )
                    faces.append(f if direction > 0 else f[::-1])
    patch(
        s, "Textile" if printed else mat, verts, tex if printed else None, faces, True
    )
    if piped or pillow:
        count = 84
        edges = []
        for j in range(count):
            angle = 2 * pi * j / count
            a, b = cos(angle), sin(angle)
            r = max(abs(a), abs(b))
            if pillow:
                t = (a / r, 0, b / r)
            elif h > d:
                t = (a / r, -0.81, b / r)
            else:
                t = (a / r, b / r, 0.847)
            edges.append(point(*t))
        cord(
            s, edges, 0.0031 if pillow else 0.00375, "WovenFawn" if pillow else "Piping"
        )


def cord(s, points, r, mat):
    from mathutils import Vector

    verts, faces = [], []
    n = 5
    for j, p in enumerate(points):
        tangent = (
            Vector(points[(j + 1) % len(points)]) - Vector(points[j - 1])
        ).normalized()
        a = tangent.cross(Vector((0.41, 0.63, 1))).normalized()
        b = tangent.cross(a).normalized()
        for k in range(n):
            angle = k * 2 * pi / n
            verts.append(tuple(Vector(p) + r * (cos(angle) * a + sin(angle) * b)))
            m = (j + 1) % len(points)
            faces.append(
                (j * n + k, j * n + (k + 1) % n, m * n + (k + 1) % n, m * n + k)
            )
    patch(s, mat, verts, None, faces, True)


def throw(s, x, y, z):
    # The profile follows the upper edge and folds vertically down the seat.
    path = [
        (0.088, 0.521),
        (0.006, 0.533),
        (-0.114, 0.531),
        (-0.204, 0.53),
        (-0.291, 0.522),
        (-0.34, 0.514),
        (-0.373, 0.502),
        (-0.394, 0.486),
        (-0.41, 0.463),
        (-0.419, 0.429),
        (-0.429, 0.374),
        (-0.449, 0.331),
        (-0.457, 0.308),
        (-0.461, 0.267),
        (-0.47, 0.176),
        (-0.49, 0.065),
    ]
    verts, uv, faces = [], [], []
    n = 39
    for j, (dy, dz) in enumerate(path):
        t = j / (len(path) - 1)
        for i in range(n + 1):
            f = i / n
            rise = (
                0.011 * sin(21 * f + 3 * t)
                + 0.009 * sin(35 * f + 4 * t)
                + 0.005 * cos(55 * f + t * 0.7)
            )
            k = min(1, max(0, (j - 6) * 0.27))
            u = x - 0.79 + f * 0.542 + 0.074 * (t - 0.3) + 0.011 * sin(10 * t + f * 3)
            v = y + dy - k * rise
            h = (
                z
                + dz
                + (1 - k) * (rise + 0.018)
                + 0.029 * t * t * sin(5 * f)
                + 0.008 * t * t * sin(14 * f)
            )
            verts.append((u, v, h))
            uv.append((f * 0.672, t * 1.633))
            if i < n and j + 1 < len(path):
                a = j * (n + 1) + i
                faces.append((a, a + n + 1, a + n + 2, a + 1))
    patch(s, "WovenFawn", verts, uv, faces, True)
    for i in range(n + 1):
        p = verts[-n - 1 + i]
        s.rod(
            "WovenFawn",
            p,
            (p[0] + 0.006, p[1] - 0.02, p[2] - 0.034 + 0.006 * sin(i * 3)),
            0.0025,
            5,
        )


def sofa(s, x, y, z):
    s.select("SeatFrame", 0.008)
    for a in (-1, 1):
        for b in (-1, 1):
            s.turned(
                "OldWalnut",
                x + a * 1.045,
                y + b * 0.332,
                [
                    (z, 0.042),
                    (z + 0.026, 0.048),
                    (z + 0.062, 0.037),
                    (z + 0.14, 0.056),
                    (z + 0.152, 0.064),
                ],
                18,
            )
    s.box("OldWalnut", x, y, z + 0.156, 2.246, 0.796, 0.064)
    s.select("Upholstery")
    color = "SofaLinen"
    cushion(s, color, (x, y, z + 0.254), (2.32, 0.812, 0.199), 1, 11)
    cushion(s, color, (x, y + 0.336, z + 0.669), (2.315, 0.17, 0.692), 12, 8)
    for j in (-1, 0, 1):
        cushion(
            s,
            color,
            (x + j * 0.665, y - 0.076, z + 0.418),
            (0.662, 0.65, 0.182),
            j + 4,
            6,
            piped=True,
        )
        cushion(
            s,
            color,
            (x + j * 0.664, y + 0.239, z + 0.756),
            (0.667, 0.214, 0.615 + (j % 2) * 0.027),
            j + 12,
            5,
            roll=j * 0.021,
            tilt=-0.139 + j * 0.024,
            piped=True,
        )
    for j in (-1, 1):
        cushion(
            s,
            color,
            (x + j * 1.089, y - 0.001, z + 0.468),
            (0.214, 0.846, 0.558),
            42 + j,
            6,
        )
        cushion(
            s,
            color,
            (x + j * 1.087, y - 0.011, z + 0.725),
            (0.224, 0.846, 0.118),
            j,
            5,
            piped=True,
        )
    cushion(
        s,
        "WovenWool",
        (x - 0.816, y - 0.018, z + 0.74),
        (0.431, 0.226, 0.414),
        39,
        2.65,
        -0.13,
        -0.227,
        0.25,
        True,
    )
    cushion(
        s,
        "Plaid",
        (x + 0.793, y - 0.012, z + 0.753),
        (0.431, 0.196, 0.481),
        70,
        2.89,
        0.178,
        -0.17,
        -0.417,
        True,
    )
    cushion(
        s,
        "WovenFawn",
        (x + 0.523, y - 0.142, z + 0.655),
        (0.396, 0.182, 0.284),
        5,
        3.54,
        0.085,
        -0.37,
        0.19,
        True,
    )
    throw(s, x, y, z)


def rug(s, x, y, z, w, d, mat):
    s.select("Pile")
    a, b = w / 2, d / 2
    key = "445364" if s.level == "F0" else "447568" if s.level == "F1" else "206987"
    left, bottom, right, top = {
        "445364": (0.068, 0.032, 0.935, 0.96),
        "447568": (0.049, 0.035, 0.94, 0.963),
        "206987": (0.104, 0.069, 0.903, 0.933),
    }[key]
    uv = [(left, bottom), (right, bottom), (right, top), (left, top)]
    if w > d:
        uv = uv[1:] + uv[:1]
    s.box("Calfskin", x, y, z + 0.008, w - 0.002, d - 0.002, 0.0158)
    patch(
        s,
        "Print" + key,
        [
            (x - a, y - b, z + 0.016),
            (x + a, y - b, z + 0.016),
            (x + a, y + b, z + 0.016),
            (x - a, y + b, z + 0.016),
        ],
        uv,
    )
    for j in (-1, 1):
        for k in range(94):
            t = (k / 94 - 0.499) * min(w, d)
            m = 0.036 + 0.012 * sin(47 * k)

            def point(amount, dz):
                return (
                    (x + t, y + j * (b + amount), z + dz)
                    if w < d
                    else (x + j * (a + amount), y + t, z + dz)
                )

            s.rod("PageBlock", point(-0.002, 0.012), point(m, 0.0018), 0.0029, 5)


def drapes(s, x, y, lo, hi, width, side):
    s.select("LinenDrapes")
    verts, uv, faces = [], [], []
    n, m = 36, 16
    for j in range(m + 1):
        t = j / m
        for i in range(n + 1):
            u = i / n
            a = side * (
                width * 0.5 - 0.067 + (0.227 + 0.115 * (1 - t)) * u
            ) + 0.018 * sin(6 * t + side)
            b = (
                0.037 * cos(9.3 * pi * u + side * t)
                + 0.007 * sin(27 * u + 5 * t)
                + 0.009 * sin(8 * t)
            )
            verts.append(
                (x + a, y + b, lo + 0.019 * sin(u * 13) * (1 - t) + (hi - lo) * t)
            )
            uv.append((u * 1.01, t * (hi - lo) / 0.44))
            k = j * (n + 1) + i
            if j < m and i < n:
                f = (k, k + 1, k + n + 2, k + n + 1)
                faces.append(f if side < 0 else f[::-1])
    patch(s, "WovenFawn", verts, uv, faces, True)
    for i in range(5):
        a = x + side * (width * 0.5 - 0.067 + 0.226 * i / 4)
        s.rod("AgedBrass", (a, y, hi - 0.008), (a, y, hi + 0.057), 0.008, 10)
