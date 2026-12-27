"""Seamless, albedo-only tiles with matching tangent normals. No source pixels."""

import numpy as np
import cv2


def relief(height, metres):
    def gradient(axis):
        return (np.roll(height, 1, axis) - np.roll(height, -1, axis)) * (
            height.shape[axis] * 0.5 / metres[1 - axis]
        )

    normals = np.stack((gradient(1), -gradient(0), np.ones_like(height)), axis=2)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    return (127.5 * normals + 127.5).round().clip(0, 255).astype(np.uint8)


def clay():
    n = 512
    rng = np.random.default_rng(92173)
    y, x = (np.mgrid[0:n, 0:n] / n).astype(np.float32)
    a = x * 10
    b = y * 8
    u, v = a % 1, b % 1
    group = (np.floor(a).astype(int) % 10) + np.floor(b).astype(int) * 10
    tone = rng.normal(1.0, 0.092, 80)[group]
    shape = 0.5 + 0.5 * np.cos(u * np.pi * 2)
    lip = np.clip((0.97 - v) * 22, 0, 1) * np.clip(v * 20, 0.0, 1.0)
    height = (shape * 0.037 + v * 0.011 + 0.004 * lip).astype(np.float32)
    tone *= (
        (0.949 + 0.051 * shape) * (0.836 + 0.164 * lip) * rng.normal(1.0, 0.026, (n, n))
    )
    colour = tone[:, :, None] * [181, 86, 52]
    return np.uint8(colour.round().clip(0, 255)), relief(height, (2.10, 2.75))


def bind(folder, name, kind, fn):
    import bpy

    tree = bpy.data.materials[name].node_tree
    bs = tree.nodes["Principled BSDF"]
    for raw, slot in zip(fn(), ("color", "normal"), strict=True):
        if raw is None:
            continue
        output = folder / (kind + "_" + slot + ".png")
        if not cv2.imwrite(str(output), raw[:, :, ::-1]):
            raise OSError(str(output))
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(output), check_existing=True)
        if slot == "color":
            tex.location = (-690, 0)
            tree.links.new(tex.outputs[0], bs.inputs["Base Color"])
        else:
            tex.location = (-920, -290)
            tex.image.colorspace_settings.name = "Non-Color"
            normal = tree.nodes.new("ShaderNodeNormalMap")
            normal.location = (-545, -390)
            tree.links.new(tex.outputs[0], normal.inputs["Color"])
            tree.links.new(normal.outputs[0], bs.inputs["Normal"])


def ripples():
    # Tileable capillary waves over a low frequency swell, under the imported light.
    n = 768
    rng = np.random.default_rng(4130)
    y, x = (np.mgrid[:n, :n] / n).astype(np.float32)
    height = np.zeros((n, n), np.float32)
    for count, band, amplitude in [
        (11, 6, 0.007),
        (17, 18, 0.00385),
        (27, 46, 0.00116),
        (31, 105, 0.00041),
    ]:
        for i in range(count):
            angle = rng.normal(0.22, 0.62)
            freq = rng.uniform(0.52, 1.48) * band
            k = round(np.sin(angle) * freq)
            m = round(np.cos(angle) * freq)
            height += np.sin((x * k + y * m + rng.uniform()) * (np.pi * 2)) * amplitude
    color = np.array([45, 88, 86])[None, None, :] * (1 + height[:, :, None] * 1.3)
    return np.uint8(color.clip(0, 255)), relief(height, (12, 12))


def paving():
    """Granite setts, 2.5 by 2.5 m, periodic stagger and shallow pointing."""
    rng = np.random.default_rng(671)
    n = 768
    y, x = (np.mgrid[:n, :n] / n).astype(np.float32)
    fine = rng.standard_normal(x.shape, dtype=np.float32)
    b = y * 18
    a = x * 12 + np.floor(b) * 0.5
    i, j = np.floor(a).astype(int) % 12, np.floor(b).astype(int) % 18
    u, v = a % 1, b % 1
    dist = (abs((u - 0.5) * 2) ** 8 + abs((v - 0.5) * 2) ** 8) ** 0.125
    moss = cv2.GaussianBlur(fine, (5, 5), 0)
    surface = np.clip((0.974 - dist + moss * 0.034) * 9, 0, 1)
    tone = rng.normal(1.0, 0.092, (12, 18))[i, j] + 0.041 * fine
    colour = surface[:, :, None] * tone[:, :, None] * [158, 147, 134] + (
        1 - surface[:, :, None]
    ) * [90, 87, 76]
    h = surface * (0.006 + tone * 0.008) + fine * 0.0007
    return np.uint8(colour.round().clip(0, 255)), relief(h, (2.5, 2.5))


def bond():
    """Neutral Flemish bond in a one-metre tile, tinted by the per-house material."""
    size = 512
    y, x = (np.mgrid[:size, :size] / size).astype(np.float32)
    rng = np.random.default_rng(8149)
    aggregate = rng.normal(0, 1, (size, size)).astype(np.float32)
    grit = cv2.GaussianBlur(aggregate, (5, 5), 0.85)
    y += grit * 0.00117
    x += aggregate * 0.00042
    course = np.floor(y * 16).astype(int)
    # A stretcher and a header alternate. Stagger a quarter turn on every course.
    u = (x * 3 + course % 2 * 0.5) % 1
    v = (y * 16) % 1
    index = (
        (course % 16) * 6
        + 2 * (np.floor(x * 3 + course % 2 * 0.5).astype(int) % 3)
        + (u >= 2 / 3).astype(int)
    )
    edge = np.minimum.reduce(
        [np.minimum(u, 1 - u) / 3, np.abs(u - 2 / 3) / 3, np.minimum(v, 1 - v) / 16]
    )
    brick = np.clip((edge - 0.00234) / 0.003, 0, 1)
    tone = rng.uniform(0.72, 1.05, 96)[index]
    value = (0.98 + (tone - 0.98) * brick) * 240 + grit * 14 + aggregate * 4
    redshift = rng.uniform(-0.041, 0.033, 96)[index] * brick
    albedo = np.stack(
        (value * (1 + redshift), value * (1 - redshift), value * (1 - redshift * 1.6)),
        2,
    )
    height = 0.0038 * brick + 0.00048 * grit + 0.001 * brick * tone
    return albedo.round().clip(0, 255).astype(np.uint8), relief(height, (1, 1))


def masonry(folder, p):
    import bpy
    from ...master import linear

    bind(folder, p.wall, "masonry", bond)
    tree = bpy.data.materials[p.wall].node_tree
    bs = tree.nodes["Principled BSDF"]
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1
    mix.inputs[7].default_value = [*linear(p.lot["wall"]), 1]
    out = bs.inputs["Base Color"].links[0].from_socket
    tree.links.new(out, mix.inputs[6])
    tree.links.new(mix.outputs[2], bs.inputs["Base Color"])
