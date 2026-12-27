"""Couple a stock list to its shelves, spines, cover art, page blocks and wear."""

from random import Random
from math import cos, sin, pi, exp
from .finish import patch
from .volume import standing, lying


def row(s, a, b, y, z, rng, detail=False):
    """Fill an actual clear width. Only the last book of a run can lean."""
    s.select("BoundVolumes")
    x = a
    previous = -1
    while b - x > 0.031:
        kind = rng.randrange(64)
        if kind % 32 == previous:
            kind = (kind + 3) % 64
        previous = kind % 32
        h = rng.uniform(0.194, 0.301)
        w = rng.triangular(0.022, 0.061, 0.041)
        catalog = s.detail.bindings
        binding = catalog[kind % len(catalog)] if catalog and kind % 5 != 1 else None
        if binding:
            w = max(0.021, min(0.071, h * binding["ratio"]))
        depth = rng.uniform(0.154, 0.204) if not detail else rng.uniform(0.14, 0.164)
        count = rng.choice([1, 1, 1, 1, 1, 1, 2, 2, 3])
        for j in range(count):
            if w > b - x:
                return
            lean = 0
            if j == count - 1 and rng.random() < 0.111:
                lean = min(b - x - w, rng.uniform(0.016, 0.054))
            back = y + rng.uniform(-0.015, 0.016)
            edition = kind if not j else (kind + 32 * j) % 64
            standing(
                s,
                x,
                back,
                z,
                w,
                depth,
                h + rng.uniform(-0.002, 0.002),
                edition,
                lean,
                int(detail) - (0 if s.detail.close_stock else 1),
                angle=rng.uniform(102, 122),
                binding=binding,
            )
            x += w + rng.uniform(0.00086, 0.0031) + lean


def shelves(s, x, y, z, w, rows, rng):
    for k in range(rows):
        bottom = z + 0.158 + k * 0.361
        a, b = x - w * 0.5 + 0.054, x + w * 0.5 - 0.057
        if w > 1.0 and rng.random() < 0.235:
            left = rng.random() < 0.42
            u = a + 0.153 if left else b - 0.153
            if left:
                a += 0.327
            else:
                b -= 0.327
            height = bottom
            for j in range(rng.randrange(3, 7)):
                depth = rng.uniform(0.155, 0.196)
                height += flat(
                    s,
                    u,
                    y - 0.046,
                    height,
                    0.248 + rng.uniform(-0.041, 0.018),
                    depth,
                    rng.uniform(0.023, 0.042),
                    rng.uniform(-0.042, 0.042),
                    rng.randrange(32),
                )
        row(s, a, b, y - 0.114, bottom, rng)
        # Shelf lip, bead and label plate.
        s.select("EdgeBead", 0.0017)
        s.box("FumedOak", x, y - 0.164, bottom - 0.012, w - 0.095, 0.009, 0.012)
        s.box("OldWalnut", x, y - 0.162, bottom - 0.024, w - 0.103, 0.007, 0.006)
        if k in (3, 5) and w > 1.1:
            s.box("AgedBrass", x, y - 0.172, bottom - 0.019, 0.158, 0.005, 0.029)
            s.box("Newsprint", x, y - 0.176, bottom - 0.019, 0.126, 0.002, 0.019)
            for sign in (-1, 1):
                s.rod(
                    "AgedBrass",
                    (x + sign * 0.071, y - 0.174, bottom - 0.019),
                    (x + sign * 0.071, y - 0.178, bottom - 0.019),
                    0.0025,
                    8,
                )


def flat(s, x, y, z, w, d, h, angle, n):
    s.select("PageStacks")
    return lying(s, x, y, z, w, d, h, angle, n, 1)


def piles(s, z):
    rng = Random("book table " + s.plan.id)
    for j in range(6):
        x = 2.078 + (j % 2) * 0.471
        y = 4.048 + (j // 2) * 0.48
        h = z + 0.78
        t = rng.uniform(-0.157, 0.19)
        n = rng.randrange(32)
        for k in range(3 + (j % 4)):
            h += flat(
                s,
                x + rng.uniform(-0.01, 0.01),
                y + rng.uniform(-0.022, 0.022),
                h,
                0.309,
                0.237,
                rng.uniform(0.026, 0.054),
                t + rng.uniform(-0.055, 0.046),
                n,
            )


def open_volume(s, x, y, z, a=0, w=0.333, d=0.229):
    """Centre crease, curled pages, exposed folios, binding boards and ribbon."""
    with s.along((x, y), (x + cos(a), y + sin(a))):
        s.select("Leafing")
        for side in (-1, 1):
            s.box(
                "Calfskin", side * w * 0.25, 0, z + 0.003, w * 0.513, d + 0.012, 0.006
            )
            s.box("PageBlock", side * w * 0.246, 0, z + 0.018, w * 0.481, d, 0.023)
        count = 48

        def page(u, v):
            f = abs(u * 2 - 1)
            t = (
                0.034
                + 0.0157 * (1 - f)
                + 0.0117 * sin(pi * f)
                - 0.015 * exp(-f * 22)
                + 0.0016 * sin(3 * f + 6 * v)
            )
            return (w * (u - 0.5), d * (v - 0.5), z + t)

        points = [page(i / count, j / 8) for j in range(9) for i in range(count + 1)]
        tex = [(i / count, j / 8) for j in range(9) for i in range(count + 1)]
        faces = []
        for j in range(8):
            for i in range(count):
                k = j * (count + 1) + i
                faces.append((k, k + 1, k + count + 2, k + count + 1))
        patch(s, "Spread", points, tex, faces, True)
        for side in (0, 1):
            for i in range(count):
                u = i / count
                a, b = page(u, side), page(u + 1 / count, side)
                s.mesh(
                    "PageBlock",
                    [(a[0], a[1], z + 0.017), (b[0], b[1], z + 0.017), b, a],
                    [(3, 2, 1, 0) if side else (0, 1, 2, 3)],
                )
        s.box("Claret", -0.007, -0.092, z + 0.008, 0.009, d * 0.718, 0.002)
        for side in (-1, 1):
            for j in range(5):
                s.box(
                    "GiltEdges",
                    side * w * 0.248,
                    -d * 0.5 - 0.00017,
                    z + 0.009 + j * 0.004,
                    w * 0.47,
                    0.00033,
                    0.00024,
                )
