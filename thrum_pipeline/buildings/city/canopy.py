"""Street planting. Folded twigs share four generated leaf sprays per material.

The crown is a separate, UV-authored mesh. Branches are tapered solids and
the trunk stays clear of the pavement. Translucent shop windows and cutout
foliage use different material modes in the baseline GLB.
"""

from math import sin, cos, tau, tanh
from random import Random
import numpy as np
import cv2


def atlas(tile=320):
    """Four sRGB colour and coverage swatches, including dilated guard texels."""
    rng = Random("Thrum deciduous 1")
    pixels = np.zeros((2 * tile, 2 * tile, 4), np.uint8)
    for index in range(4):
        col, row = index % 2, 1 - index // 2
        panel = pixels[row * tile : (row + 1) * tile, col * tile : (col + 1) * tile]

        def px(p):
            return round(p[0] * (tile - 1)), round((1 - p[1]) * (tile - 1))

        def stick(a, b, n):
            cv2.line(panel, px(a), px(b), (55, 80, 89, 255), n)

        def leaf(origin, angle, size):
            f = np.array([cos(angle), sin(angle)]) * size
            p = np.array([-f[1], f[0]]) * rng.uniform(0.24, 0.43)
            edge = [
                origin,
                origin + f * 0.23 + p * 0.89,
                origin + f * 0.49 + p,
                origin + f * 0.81 + p * 0.51,
                origin + f,
                origin + f * 0.82 - p * 0.50,
                origin + f * 0.44 - p * 0.91,
                origin + f * 0.18 - p * 0.79,
            ]
            gain = rng.uniform(0.68, 1.28)
            red, green, blue = [
                (113, 147, 55),
                (84, 123, 54),
                (133, 153, 67),
                (74, 112, 42),
            ][index]
            tone = tuple(round(c * gain) for c in (blue, green, red))
            cv2.fillPoly(panel, [np.int32([px(v) for v in edge])], (*tone, 255))
            cv2.line(
                panel,
                px(origin),
                px(origin + f * 0.72),
                (*[round(c * 1.14) for c in tone], 255),
                1,
            )

        last = np.array([0.5, 0.015])
        leaves = []
        for i in range(12):
            curr = np.array([0.5 + 0.048 * sin(i * 0.36 + index), 0.104 + 0.064 * i])
            stick(last, curr, 3 - i // 6)
            side = (-1) ** i
            prev = curr
            tip = curr + np.array(
                [
                    side * rng.uniform(0.255, 0.342) * (0.95 - 0.32 * (i / 11) ** 3),
                    rng.uniform(0.044, 0.144),
                ]
            )
            for j in range(1, 6):
                node = curr + (tip - curr) * j / 5 + np.array([0, 0.021 * sin(j * 0.8)])
                stick(prev, node, 2 if j < 3 else 1)
                for k in (-1, 1):
                    angle = (0.26 + k * rng.uniform(0.51, 1.56)) * side + (
                        0.5 - 0.5 * side
                    ) * tau / 2
                    leaves.append((node, angle, rng.uniform(0.077, 0.125)))
                prev = node
            last = curr
        leaves.append((last, tau / 4, 0.14))
        rng.shuffle(leaves)
        for origin, angle, size in leaves:
            leaf(origin, angle, size)
        panel[:3] = panel[-3:] = 0
        panel[:, :3] = panel[:, -3:] = 0
        # Avoid a dark fringe on lower mips while retaining exact alpha coverage.
        mask = panel[:, :, 3] == 0
        panel[mask, :3] = cv2.dilate(panel[:, :, :3], np.ones((7, 7), np.uint8))[mask]
    return pixels


def prune(point, y):
    # Narrow the crown below the shop awnings. The same field deforms both
    # branches and leaves. No clipped cards or exposed cut surfaces.
    a, b, z = point
    span = min(1.0, max(0.0, (z - 4.1) / 1.22))
    limit = (1.016 + 0.99 * span) if b > y else (0.777 + 1.52 * span)
    radius = abs(b - y)
    if radius > 0.47:
        b = y + (0.47 + (limit - 0.47) * tanh((radius - 0.47) / (limit - 0.47))) * (
            1 if b > y else -1
        )
    return (a, b, z)


def crown(s, seed, x, y, height, index):
    from mathutils import Vector

    rand = Random(f"crown.{seed}")
    base = Vector((x, y, 0))

    def point(dx, dy, z):
        return base + Vector((dx, dy, z))

    def offset(phi, r, z):
        return Vector((r * cos(phi), r * sin(phi), z))

    s.select(f"Branches{index}")

    def limb(a, b, r, t, n=5):
        axis = (b - a).normalized()
        u = axis.orthogonal().normalized()
        v = axis.cross(u)
        ring = [u * cos(tau * j / n) + v * sin(tau * j / n) for j in range(n)]
        verts = [p + q * w for p, w in ((a, r), (b, t)) for q in ring]
        faces = [(j, (j + 1) % n, n + (j + 1) % n, n + j) for j in range(n)]
        faces.extend([tuple(reversed(range(n))), tuple(range(n, 2 * n))])
        s.mesh("Plant.Bark", [prune(v, y) for v in verts], faces)

    root = point(0, 0, -0.055)
    waist = point(-0.022, 0.025, 0.32)
    fork = point(rand.uniform(-0.135, 0.145), rand.uniform(-0.12, 0.11), 2.49)
    mid = fork + offset(rand.random() * tau, 0.104, height * 0.67 - 2.49)
    top = mid + offset(rand.random() * tau, 0.197, height * 0.85 - mid.z)
    limb(root, waist, 0.23, 0.163, 12)
    limb(waist, fork, 0.165, 0.124, 11)
    limb(fork, mid, 0.13, 0.082, 9)
    limb(mid, top, 0.09, 0.031, 7)
    for k in range(6):
        limb(root + offset(k * tau / 6, 0.187, 0.043), waist, 0.074, 0.04, 5)
    shoots = []
    for j in range(16):
        phi = j * 2.39996 + rand.uniform(-0.23, 0.23)
        f = j / 15
        origin = fork.lerp(mid, 2 * f) if f < 0.5 else mid.lerp(top, (f - 0.5) * 1.6)
        radial = rand.uniform(0.92, 1.17) * height * 0.188 * (1 - 0.66 * f**3)
        elbow = origin + offset(phi + 0.17, radial * 0.54, rand.uniform(0.36, 0.57))
        tip = origin + offset(phi, radial, rand.uniform(0.78, 1.33) * (1 - 0.31 * f))
        limb(origin, elbow, 0.066, 0.042, 6)
        limb(elbow, tip, 0.045, 0.02)
        for sign in (-1, 1):
            limb_start = elbow.lerp(tip, rand.uniform(0.16, 0.54))
            end = tip + offset(
                phi + sign * 0.99, rand.uniform(0.32, 0.68), rand.uniform(0.13, 0.5)
            )
            limb(limb_start, end, 0.027, 0.009)
            for k in range(3):
                node = limb_start.lerp(end, (k + 1) / 3)
                bearing = phi + sign * (0.39 + k * 0.59) + rand.uniform(-0.51, 0.51)
                twig = node + offset(
                    bearing, rand.uniform(0.24, 0.52), rand.uniform(-0.19, 0.33)
                )
                limb(node, twig, 0.012, 0.005, 4)
                for side in (-1, 0, 1):
                    a = bearing + side * 1.12 + rand.uniform(-0.54, 0.54)
                    pitch = (
                        rand.uniform(-0.59, 1.1) if side else rand.uniform(0.03, 1.21)
                    )
                    if twig.z < 3.51:
                        pitch = max(-0.17, pitch)
                    if twig.z > height - 0.62:
                        pitch = min(0.39, pitch)
                    vec = offset(a, cos(pitch), sin(pitch))
                    across = offset(a + tau / 4, 1, 0)
                    twist = rand.uniform(-1.43, 1.43)
                    cross = across * cos(twist) + vec.cross(across) * sin(twist)
                    size = rand.uniform(0.735, 1.189)
                    shoots.append(
                        (
                            twig
                            if not side
                            else node.lerp(twig, rand.uniform(0.21, 0.89)),
                            vec * size,
                            cross * (size * rand.uniform(0.7, 1.06)),
                            rand.randrange(4),
                        )
                    )
    s.select(f"Canopy{index}")
    uv = []
    for a, d, v, swatch in shoots:
        bend = d.cross(v).normalized() * rand.uniform(-0.163, 0.165)
        corners = [
            a + d * t + v * side + bend * (1 if t == 0.49 else 0)
            for t in (0, 0.49, 1)
            for side in (-0.5, 0.5)
        ]
        s.mesh(
            "Plant.Leaves", [prune(v, y) for v in corners], [(0, 1, 3, 2), (2, 3, 5, 4)]
        )
        uv.extend(
            [
                ((swatch % 2 + i) / 2, (swatch // 2 + t) / 2)
                for t in (0, 0.49, 1)
                for i in (0, 1)
            ]
        )
    return s.key, np.float32(uv)


def finish(canopies, folder):
    import bpy

    path = folder / "leaves.png"
    if not cv2.imwrite(str(path), atlas()):
        raise OSError("Could not save procedural leaf texture")
    material = bpy.data.materials["Plant.Leaves"]
    material.use_backface_culling = False
    tree = material.node_tree
    bs = tree.nodes["Principled BSDF"]
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.location = (-730, 140)
    tex.image = bpy.data.images.load(str(path))
    tex.image.name = "Leaf sprays"
    clip = tree.nodes.new("ShaderNodeMath")
    clip.operation = "GREATER_THAN"
    clip.inputs[1].default_value = 0.43
    clip.location = (-430, -120)
    tree.links.new(tex.outputs["Color"], bs.inputs["Base Color"])
    tree.links.new(tex.outputs["Alpha"], clip.inputs[0])
    tree.links.new(clip.outputs[0], bs.inputs["Alpha"])
    for name, coords in canopies:
        mesh = bpy.data.objects[name].data
        layer = mesh.uv_layers.active
        for loop in mesh.loops:
            layer.data[loop.index].uv = coords[loop.vertex_index]
        mesh["preserve_uv"] = True
        mesh.update()
