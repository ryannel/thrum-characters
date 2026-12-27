"""Lot-local construction coordinates X along the frontage, Y into the lot, Z up."""

from contextlib import contextmanager
from math import hypot, cos, sin, pi, atan2
from ..section import Assembly
from ..surfaces import MATERIALS

PALETTE = {
    "Oxblood": ("8b3429", 0.369, 0.012, "stone"),
    "Nickel": ("d6d3c9", 0.22, 0.82, None),
    "Silvered": ("e7eff8", 0.04, 1, None),
    "Cream": ("efc58d", 0.8, 0, "stone"),
    "Mint": ("c3cdb3", 0.78, 0, "stone"),
    "Peach": ("f0a180", 0.77, 0, "stone"),
    "Bath": ("e4c18e", 0.76, 0, "stone"),
    "BrownBrick": ("baae9b", 0.84, 0, "brick"),
    "Olive": ("888249", 0.49, 0, "wood"),
    "Claret": ("792f3d", 0.51, 0, "wood"),
    "Marine": ("245365", 0.47, 0, "wood"),
    "Pine": ("23513b", 0.49, 0, "wood"),
    "Plum": ("653748", 0.53, 0, "wood"),
    "Gold": ("f2cb80", 0.32, 0.42, None),
    "Lead": ("535761", 0.52, 0.35, "stone"),
    "Stucco": ("e7d4b8", 0.86, 0, "stone"),
    "Display": ("292422", 0.67, 0, None),
    "Curtain": ("d7be92", 0.88, 0, "stone"),
    "Ink": ("3a3935", 0.7, 0, None),
    "Paving": ("beafa1", 0.84, 0, "stone"),
    "Road": ("686664", 0.85, 0, "stone"),
    "Terracotta": ("b46649", 0.69, 0, "stone"),
    "Tile": ("f1e2c9", 0.33, 0, "stone"),
    "Sage": ("638077", 0.8, 0, "stone"),
    "Ochre": ("c99447", 0.8, 0, "stone"),
    "Rug": ("a64e37", 0.92, 0, "stone"),
    "Linen": ("f3e7d7", 0.87, 0, "stone"),
    "Mahogany": ("733a26", 0.49, 0, "wood"),
    "Velvet": ("a2443b", 0.83, 0, "stone"),
    "Forest": ("365143", 0.79, 0, "stone"),
    "Plaster": ("fcf0d4", 0.83, 0, "stone"),
    "Felt": ("4a696d", 0.87, 0, "stone"),
    "Light": ("ffe8ac", 0.44, 0, None),
    "Plants": ("427b45", 0.77, 0, "stone"),
    "Leaf": ("87a649", 0.71, 0, None),
    "Shadow": ("181f22", 0.85, 0, None),
}


def rectangle(x0, x1, z0, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


class Lot(Assembly):
    def __init__(self, plan):
        self.plan = plan
        self.parts = {}
        self.doors = {}
        self.labels = []
        self.rooms = []
        self.openings = []
        self.windows = []
        self.lights = []
        self.level = "F0"
        self.origin = (0, 0)
        self.axis = (1, 0)
        self.a = self.rise = 1.0

    def world(self, x, y, z):
        u, v = self.axis
        return (self.origin[0] + u * x - v * y, self.origin[1] + v * x + u * y, z)

    def select(self, name, bevel=0, pivot=None):
        self.key = f"{self.plan.id}.{self.level}.{name}"
        super().select(self.key, bevel, pivot)

    @contextmanager
    def along(self, a, b):
        old = self.origin, self.axis
        # Compose nested coordinates, for example a mirror in a rotated WC.
        a, b = self.world(*a, 0)[:2], self.world(*b, 0)[:2]
        self.origin = a
        length = hypot(b[0] - a[0], b[1] - a[1])
        self.axis = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        try:
            yield length
        finally:
            self.origin, self.axis = old

    def block(self, mat, x0, x1, y0, y1, z0, z1):
        self.box(
            mat, (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, x1 - x0, y1 - y0, z1 - z0
        )

    def panel(self, mat, x0, x1, y, z0, z1):
        self.mesh(
            mat, [(x, y, z) for x, z in rectangle(x0, x1, z0, z1)], [(0, 1, 2, 3)]
        )

    def turned(self, mat, x, y, profile, n=12):
        """Rotational solid specified by ascending (height, radius) rings."""
        v = [
            (x + r * cos(a * 2 * pi / n), y + r * sin(a * 2 * pi / n), z)
            for z, r in profile
            for a in range(n)
        ]
        faces = [tuple(range(n - 1, -1, -1)), tuple(range(len(v) - n, len(v)))]
        for idx in range(len(profile) - 1):
            for j in range(n):
                a = idx * n + j
                b = idx * n + (j + 1) % n
                faces.append((a, b, b + n, a + n))
        self.mesh(mat, v, faces)

    def oval(self, mat, x, y, z, rx, ry, rz, n=10):
        rings = [(cos(q * pi / 5), sin(q * pi / 5)) for q in (-2, -1, 0, 1, 2)]
        v = [
            (
                x + rx * r * cos(a * 2 * pi / n),
                y + ry * r * sin(a * 2 * pi / n),
                z + rz * k,
            )
            for r, k in rings
            for a in range(n)
        ]
        faces = [tuple(range(n - 1, -1, -1)), tuple(range(len(v) - n, len(v)))]
        faces.extend(
            (a, b, b + n, a + n)
            for a, b in (
                (idx * n + j, idx * n + (j + 1) % n)
                for idx in range(4)
                for j in range(n)
            )
        )
        self.mesh(mat, v, faces)

    def light(self, x, y, z, watts, soft=0.19):
        self.lights.append(
            dict(
                position=self.world(x, y, z), energy=watts, soft=soft, layer=self.level
            )
        )

    def sign(self, text, x, y, z, w, h, material="Gold", name="Fascia"):
        self.labels.append(
            (
                f"{self.plan.id}.{self.level}.{name}",
                text,
                self.world(x, y, z),
                w,
                h,
                material,
                atan2(self.axis[1], self.axis[0]),
            )
        )


def install_palette():
    MATERIALS.update(PALETTE)
