"""Planar construction geometry. Local x reads left to right, y points into the room."""

from math import cos, sin, pi, sqrt
from dataclasses import dataclass, field

from .survey import SIDES


@dataclass
class Part:
    vertices: list = field(default_factory=list)
    faces: list = field(default_factory=list)
    materials: list = field(default_factory=list)
    pivot: tuple = (0, 0, 0)
    bevel: float = 0


def area(points):
    return (
        sum(a * d - b * c for (a, b), (c, d) in zip(points, points[1:] + points[:1]))
        / 2
    )


def arc(x, z, radius, start=0, stop=pi, count=24):
    return [
        (
            x + radius * cos(start + (stop - start) * i / count),
            z + radius * sin(start + (stop - start) * i / count),
        )
        for i in range(count + 1)
    ]


def crown(a):
    radius = a["width"] / 2
    top = a["height"] + a["sill"]
    rise = radius * 0.18 if a["kind"] == "door" else radius
    r = (radius**2 + rise**2) / (2 * rise)
    return a["center"], top - r, r


def outline(a):
    from math import acos

    x, z, r = crown(a)
    if a["kind"] == "round":
        return arc(x, z, r, 0, 2 * pi, 48)[:-1]
    h = a["width"] / 2
    if a.get("flat"):
        top = a["sill"] + a["height"]
        return [(x - h, a["sill"]), (x + h, a["sill"]), (x + h, top), (x - h, top)]
    start = acos(min(1, h / r))
    return [(x - h, a["sill"]), (x + h, a["sill"])] + arc(x, z, r, start, pi - start)


class Assembly:
    def __init__(self, design):
        from .design import validate

        validate(design)
        self.timber = design.get("style") == "timber"
        self.spec = {
            **design,
            "walls": {
                k: [dict(a, flat=self.timber) for a in wall]
                for k, wall in design["walls"].items()
            },
        }
        self.parts = {}
        self.doors = {}
        self.side = None
        self.a = design["width"] / 2
        self.b = design["depth"] / 2
        self.e = design["eaves"]
        self.rise = design["rise"]
        self.floor = next(
            o["sill"]
            for wall in design["walls"].values()
            for o in wall
            if o["kind"] == "door"
        )

    def world(self, x, y, z):
        if self.side is None:
            return (x, y, z)
        return (
            (x, y - self.b, z),
            (self.a - y, x, z),
            (-x, self.b - y, z),
            (y - self.a, -x, z),
        )[SIDES.index(self.side)]

    def select(self, name, bevel=0, pivot=None):
        self.part = self.parts.setdefault(name, Part(bevel=bevel))
        if pivot is not None:
            self.part.pivot = self.world(*pivot)

    def mesh(self, material, vertices, faces):
        p = self.part
        offset = len(p.vertices)
        p.vertices.extend(self.world(*v) for v in vertices)
        p.faces.extend(tuple(offset + i for i in face) for face in faces)
        p.materials.extend([material] * len(faces))

    def prism(self, material, points, y0, y1, holes=()):
        """Extrude a section with consistently wound returns, including cut reveals."""
        from mathutils import Vector
        from mathutils.geometry import tessellate_polygon

        if y1 <= y0:
            raise ValueError(f"Bad depth on {material}")
        loops = [points, *holes]
        loops = [
            p if (area(p) > 0) == (i == 0) else p[::-1] for i, p in enumerate(loops)
        ]
        xy = sum(loops, [])
        n = len(xy)
        if holes:
            cap = tessellate_polygon([[Vector(v) for v in loop] for loop in loops])
            measured = sum(abs(area([xy[i] for i in t])) for t in cap)
            if abs(measured - sum(map(area, loops))) > 1e-5:
                raise ValueError("Invalid wall triangulation")
            cap = [t if area([xy[i] for i in t]) > 0 else t[::-1] for t in cap]
        else:
            cap = [tuple(range(n))]
        faces = cap + [tuple(i + n for i in reversed(t)) for t in cap]
        start = 0
        for loop in loops:
            for j in range(len(loop)):
                u, v = start + j, start + (j + 1) % len(loop)
                faces.append((u, u + n, v + n, v))
            start += len(loop)
        self.mesh(material, [(x, y, z) for y in (y0, y1) for x, z in xy], faces)

    def box(self, material, x, y, z, w, d, h):
        if min(w, d, h) <= 0:
            raise ValueError(f"Invalid {material} size {(w, d, h)}")
        self.prism(
            material,
            [
                (x - w / 2, z - h / 2),
                (x + w / 2, z - h / 2),
                (x + w / 2, z + h / 2),
                (x - w / 2, z + h / 2),
            ],
            y - d / 2,
            y + d / 2,
        )

    def bar(self, material, a, b, y, width, depth):
        x, z = a
        u, v = b
        scale = width / (2 * sqrt((u - x) ** 2 + (v - z) ** 2))
        dx, dz = (z - v) * scale, (u - x) * scale
        self.prism(
            material,
            [(x - dx, z - dz), (u - dx, v - dz), (u + dx, v + dz), (x + dx, z + dz)],
            y - depth / 2,
            y + depth / 2,
        )

    def band(self, material, x, z, inner, outer, start, stop, y0, y1, count=24):
        self.prism(
            material,
            arc(x, z, outer, start, stop, count) + arc(x, z, inner, stop, start, count),
            y0,
            y1,
        )

    def rod(self, material, a, b, radius, count=12):
        from mathutils import Vector

        axis = (Vector(b) - Vector(a)).normalized()
        u = axis.orthogonal().normalized()
        v = axis.cross(u)
        ring = [
            (cos(2 * pi * i / count) * u + sin(2 * pi * i / count) * v) * radius
            for i in range(count)
        ]
        vertices = [Vector(p) + r for p in (a, b) for r in ring]
        faces = [tuple(reversed(range(count))), tuple(range(count, 2 * count))]
        for i in range(count):
            j = (i + 1) % count
            faces.append((i, j, j + count, i + count))
        self.mesh(material, vertices, faces)
