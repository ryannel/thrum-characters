"""Generate deciduous street trees from a seed. One reusable, opaque mesh per tree."""

from math import cos, sin, tau
from random import Random
from mathutils import Vector
import bpy


COLORS = {
    "Bark": (0.137, 0.072, 0.044),
    "Underside": (0.036, 0.079, 0.023),
    "Green": (0.081, 0.177, 0.042),
    "Lime": (0.143, 0.276, 0.058),
    "Shoots": (0.216, 0.344, 0.088),
    "Bronze": (0.269, 0.181, 0.036),
}


def linden(seed, x=0, y=0, height=7.6):
    rng = Random(seed)
    vertices = []
    faces = []
    ids = []

    def point(v):
        vertices.append(tuple(Vector(v) * (height / 7.6)))
        return len(vertices) - 1

    def polygon(mat, vs):
        faces.append(tuple(vs))
        ids.append(mat)

    def wood(a, b, r, s, n=7):
        a, b = Vector(a), Vector(b)
        u = (b - a).orthogonal().normalized()
        v = (b - a).normalized().cross(u)
        ring = [u * cos(tau * i / n) + v * sin(tau * i / n) for i in range(n)]
        lo = [point(a + q * r) for q in ring]
        hi = [point(b + q * s) for q in ring]
        for j in range(n):
            polygon(0, [lo[j - 1], lo[j], hi[j], hi[j - 1]])
        polygon(0, lo[::-1])
        polygon(0, hi)

    def tuft(center, r, h, col):
        # Uneven rings with a darker underside. No alpha cards or image textures.
        u, v, w = center
        n = 6
        low = point((u, v, w - h * 0.78))
        high = point((u, v, w + h))
        phase = rng.random() * tau
        prev = []
        for k in range(2):
            ring = []
            for j in range(n):
                theta = phase + tau * (j + 0.45 * k) / n
                a = r * rng.uniform(0.78, 1.14)
                ring.append(
                    point(
                        (
                            u + cos(theta) * a,
                            v + sin(theta) * a,
                            w + h * (k - 0.42 + rng.uniform(-0.24, 0.15)),
                        )
                    )
                )
            for j in range(n):
                if not k:
                    polygon(max(1, col - 1), [low, ring[j], ring[j - 1]])
                else:
                    polygon(col, [prev[j - 1], prev[j], ring[j - 1]])
                    polygon(col, [prev[j], ring[j], ring[j - 1]])
                    polygon(min(4, col + 1), [ring[j - 1], ring[j], high])
            prev = ring

    wood((0, 0, -0.14), (0.012, -0.02, 0.268), 0.249, 0.188, 12)
    wood((0.012, -0.02, 0.245), (-0.052, 0.085, 2.77), 0.192, 0.148, 11)
    wood((-0.052, 0.085, 2.688), (0.072, 0.075, 4.35), 0.145, 0.124, 10)
    wood((0.072, 0.075, 4.31), (-0.018, 0.032, 6.73), 0.124, 0.045, 10)
    clusters = []
    for j in range(18):
        t = tau * j * 0.381966
        z = 2.27 + j * 0.192
        ztop = 4.23 + j * 0.155 + rng.uniform(-0.25, 0.25)
        length = (1.34 if j < 12 else 0.88) * rng.uniform(0.83, 1.13)
        origin = Vector((0.008, 0.061, z))
        elbow = Vector((cos(t) * length * 0.61, sin(t) * length * 0.61, z + 0.67))
        end = Vector((cos(t) * length, sin(t) * length, ztop))
        wood(origin, elbow, 0.087, 0.059)
        wood(elbow, end, 0.063, 0.032)
        for k in (-1, 1):
            v = Vector(
                (
                    cos(t + k * 0.85) * 0.41,
                    sin(t + k * 0.85) * 0.41,
                    rng.uniform(0.22, 0.6),
                )
            )
            base = end.lerp(elbow, 0.23)
            wood(base, end + v, 0.039, 0.011, 5)
            clusters.append((end + v, j))
    start = len(vertices)
    for center, j in clusters:
        hue = 2 if j < 9 else 3
        tuft(center, 0.56, 0.67, hue)
        for i in range(8):
            t = tau * i / 8 + rng.uniform(-0.15, 0.15)
            v = Vector((cos(t) * 0.463, sin(t) * 0.463, rng.uniform(-0.44, 0.45)))
            tuft(
                center + v,
                rng.uniform(0.23, 0.372),
                rng.uniform(0.339, 0.495),
                hue + rng.choice([-1, 0, 0, 0, 0, 1]),
            )
    mesh = bpy.data.meshes.new(f"Linden.{seed}")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.collection.objects.link(obj)
    for name, color in COLORS.items():
        key = "Plant." + name
        m = bpy.data.materials.get(key)
        if not m:
            m = bpy.data.materials.new(key)
            m.use_nodes = True
            m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (
                *color,
                1,
            )
            m.node_tree.nodes["Principled BSDF"].inputs[
                "Roughness"
            ].default_value = 0.88
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", ids)
    obj.location = (x, y, 0)
    return obj, vertices[start:]
