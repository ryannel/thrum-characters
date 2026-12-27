"""Small-scale street details, shared between market blocks. Metres, Z up."""

from math import sin, cos, tau, sqrt
from functools import lru_cache
import cv2
import numpy as np


@lru_cache(maxsize=1)
def surface():
    """A repeatable 14 m section of asphalt, free of cast shadows or highlights."""
    rng = np.random.default_rng(1284)
    h, w = 704, 1280
    y, x = np.mgrid[:h, :w].astype(np.float32)
    y = (y + 0.5) / h
    x = (x + 0.5) / w

    def noise(u, v):
        field = rng.standard_normal((v, u), np.float32)
        return cv2.remap(
            field, x * u, y * v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP
        )

    grit = rng.standard_normal((h, w), np.float32)
    result = (
        94
        + noise(7, 5) * 2.44
        + noise(18, 9) * 2.12
        + noise(85, 55) * 1.95
        + noise(308, 168) * 2.55
        + grit * 6.6
    )
    across = y * 7.7 + noise(6, 14) * 0.036 + noise(44, 55) * 0.018
    # Tread wear and the boundary of the parking strip.
    for center, weight in [(1.55, 3.8), (3.255, 4.7), (4.1, 5.4), (5.85, 4.9)]:
        result -= weight * np.exp(-(((across - center) / 0.187) ** 2))
    result += np.where(across < 0.508, 6.6, 0)
    # Repaired cracks in the surface. Keep their geometry out of the texture repeat edges.
    repair = np.zeros((h, w), np.uint8)
    for k in range(25):
        a, b = rng.uniform(185, w - 196), rng.uniform(97, h - 114)
        phi = rng.uniform(0, tau)
        for j in range(int(rng.integers(10, 32))):
            theta = phi + rng.normal(0, 0.61)
            length = rng.uniform(1, 8)
            u, v = a + cos(theta) * length, b + sin(theta) * length
            if min(u, w - u, v, h - v) < 9:
                break
            cv2.line(
                repair,
                (round(a), round(b)),
                (round(u), round(v)),
                150,
                int(rng.integers(1, 3)),
                cv2.LINE_AA,
            )
            a, b = u, v
    result -= repair.astype(float) * 0.142
    tones = np.stack([result - 0.5, result - 0.2, result + 1.6], axis=2)
    # Two narrow lines, with worn edges and fine breakup instead of extra transparent layers.
    for pos in (0.412, 0.588):
        paint = (np.abs(y * 7.7 - pos) < (0.043 + grit * 0.005)) & (grit < 1.53)
        coverage = np.clip(0.77 + noise(162, 48) * 0.14 + grit * 0.095, 0.05, 0.996)
        tones[paint] += coverage[paint, None] * ([72.0, 164.0, 208.0] - tones[paint])
    ok, encoded = cv2.imencode(
        ".jpg", np.uint8(np.clip(tones, 0, 255)), [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    if not ok:
        raise ValueError("Asphalt texture encoding failed")
    return encoded.tobytes()


def finish(folder, seed):
    import bpy

    path = folder / "asphalt.jpg"
    path.write_bytes(surface())
    mat = bpy.data.materials["Road"]
    tree = mat.node_tree
    bs = tree.nodes["Principled BSDF"]
    tile = tree.nodes.new("ShaderNodeTexImage")
    tile.location = (-635, 355)
    tile.image = bpy.data.images.load(str(path))
    tile.image.name = "Asphalt"
    tree.links.new(tile.outputs["Color"], bs.inputs["Base Color"])
    highway = bpy.data.objects["Road.Public.Highway"].data
    for poly in highway.polygons:
        if abs(poly.normal.z) < 0.98 or highway.materials[poly.material_index] != mat:
            continue
        for index in poly.loop_indices:
            x, y, _ = highway.vertices[highway.loops[index].vertex_index].co
            highway.uv_layers.active.data[index].uv = (
                (x + seed * 3.13 % 14) / 14,
                (y + 11.0) / 7.7,
            )
    highway["preserve_uv"] = True
    highway.update()


def hatch(s, x, y):
    s.select("AccessCovers")
    s.turned("Iron", x, y, [(-0.135, 0.391), (-0.116, 0.391), (-0.115, 0.375)], 24)
    s.turned("Lead", x, y, [(-0.117, 0.348), (-0.114, 0.348)], 24)
    for j in range(-6, 7):
        a = j * 0.05
        s.box("Iron", x + a, y, -0.111, 0.016, 2 * sqrt(0.335**2 - a * a), 0.008)
    for i in (-1, 1):
        s.box("Iron", x, y + 0.102 * i, -0.107, 0.608, 0.025, 0.01)


def hoop(s, x, y):
    s.select("CycleStands")
    pts = [
        (-0.411, 0),
        (-0.411, 0.714),
        (-0.374, 0.808),
        (-0.3, 0.842),
        (0.3, 0.842),
        (0.374, 0.808),
        (0.411, 0.714),
        (0.411, 0),
    ]
    for (u, z), (v, h) in zip(pts, pts[1:]):
        s.rod("Iron", (x + u, y, z), (x + v, y, h), 0.028, 7)
    for side in (-1, 1):
        s.turned(
            "Iron", x + side * 0.411, y, [(0, 0.06), (0.02, 0.06), (0.036, 0.039)], 8
        )


def cycle(s, x, y, paint, direction):
    """A locked city bicycle. Spokes and stays have real thickness."""

    def pt(dx, dz, dy=0):
        return x + direction * dx, y + dy, dz

    def bar(col, a, b, r=0.016, n=6):
        s.rod(col, pt(*a), pt(*b), r, n)

    def ring(cx, cz, radius, width, col, n=26, sides=5, dy=0):
        verts = []
        for i in range(n):
            angle = tau * i / n
            for j in range(sides):
                radial = radius + width * cos(tau * j / sides)
                verts.append(
                    pt(
                        cx + cos(angle) * radial,
                        cz + sin(angle) * radial,
                        dy + width * sin(tau * j / sides),
                    )
                )
        faces = []
        for i in range(n):
            k = (i + 1) % n
            for j in range(sides):
                m = (j + 1) % sides
                face = (i * sides + j, i * sides + m, k * sides + m, k * sides + j)
                faces.append(face if direction == 1 else face[::-1])
        s.mesh(col, verts, faces)

    s.select("Bicycle")
    for centre in (-0.516, 0.514):
        ring(centre, 0.35, 0.328, 0.022, "Ink", 32, 7)
        ring(centre, 0.35, 0.302, 0.009, "Lead", 30, 4)
        for j in range(12):
            phi = tau * j / 12
            bar(
                "Lead",
                (centre, 0.35, 0.014 * (-1) ** j),
                (centre + 0.30 * cos(phi), 0.35 + 0.30 * sin(phi)),
                0.0023,
                3,
            )
        bar("Lead", (centre, 0.35, -0.056), (centre, 0.35, 0.056), 0.019)
    seat = (-0.185, 0.793)
    drive = (-0.067, 0.288)
    neck = (0.352, 0.785)
    for a, b in [
        (seat, drive),
        (seat, neck),
        (neck, (0.4, 0.604)),
        ((0.398, 0.618), drive),
    ]:
        bar(paint, a, b, 0.023)
    for joint in (seat, (0.4, 0.634)):
        bar(paint, (*joint, -0.046), (*joint, 0.046), 0.017)
    bar("Lead", (*drive, -0.079), (*drive, 0.079), 0.022)
    ring(-0.516, 0.35, 0.025, 0.006, "Iron", 12, 4, -0.062)
    for k in range(5):
        angle = tau * k / 5
        bar(
            "Lead",
            (*drive, -0.062),
            (-0.067 + 0.091 * cos(angle), 0.288 + 0.091 * sin(angle), -0.062),
            0.006,
            4,
        )
    for side in (-1, 1):
        for a, b in [
            (seat, (-0.516, 0.35)),
            (drive, (-0.516, 0.35)),
            ((0.4, 0.634), (0.514, 0.35)),
        ]:
            bar(paint, (*a[:2], side * 0.043), (*b[:2], side * 0.043), 0.011)
        bar(
            "Ink",
            (-0.516, 0.35 + side * 0.025, -0.062),
            (-0.067, 0.288 + side * 0.089, -0.062),
            0.006,
        )
        bar(
            "Lead",
            (*drive, side * 0.075),
            (-0.067 + side * 0.142, 0.288 + 0.073 * side, side * 0.075),
            0.011,
        )
        s.box(
            "Ink",
            *pt(-0.067 + side * 0.142, 0.288 + 0.073 * side, side * 0.102),
            0.061,
            0.078,
            0.018,
        )
        bar("Lead", (0.316, 1.017, side * 0.124), (0.227, 1.052, side * 0.239), 0.014)
        bar(
            "Mahogany", (0.234, 1.05, side * 0.221), (0.143, 1.053, side * 0.241), 0.019
        )
    ring(-0.067, 0.288, 0.089, 0.009, "Lead", 16, 4, -0.062)
    bar("Lead", seat, (-0.217, 0.936))
    s.oval("Mahogany", *pt(-0.219, 0.938), 0.124, 0.069, 0.037)
    bar("Lead", neck, (0.316, 1.017))
    bar("Lead", (0.316, 1.017, -0.136), (0.316, 1.017, 0.136))
    bar("Iron", (0.352, 0.765), (0.423, 0.765), 0.014)
    s.oval("Ivory", *pt(0.428, 0.765), 0.033, 0.035, 0.038, 7)
    # A bent lock over the top tube and the stand.
    bar("Brass", (-0.105, 0.802, -0.028), (-0.105, 0.896, 0.077), 0.013)
    bar("Brass", (-0.105, 0.896, 0.077), (-0.105, 0.81, 0.19), 0.013)
    bar("Iron", (-0.105, 0.81, 0.19), (-0.105, 0.75, 0), 0.014)
    bar("Iron", (-0.105, 0.75, 0), (-0.105, 0.802, -0.028), 0.015)


def dress(s, seed, length):
    from .neighbourhood import stations

    hatch(s, (5.83 + (seed % 5) * 6.11) * length / 42, -5.074)
    _, x, _ = stations(seed, length)
    hoop(s, x, -2.62)
    if seed % 3 != 1:
        cycle(
            s,
            x,
            -2.783,
            ("Marine", "Red", "Forest", "Brass")[seed % 4],
            1 if seed % 4 < 2 else -1,
        )
