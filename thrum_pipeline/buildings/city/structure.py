"""Party walls, rear return, slate roofs and chimneys. Dimensions are in metres."""

from .facade import sash
from .geometry import rectangle


def enclosure(s):
    p = s.plan
    w, d, h, e, b = p.w, p.depth, p.height, p.extra, p.elbow
    full = p.mode == "full"
    for i, (z, top) in enumerate(zip([0] + p.levels[1:], p.levels[1:] + [h])):
        s.level = f"F{i}"
        s.select("LeftParty")
        # The outer party faces stop just short of the adjoining lot plane.
        if p.lot.get("left_corner"):
            s.block(p.lot["finish"], 0.002, 0.22, d - 0.22, d + e - 0.22, z, top)
            with s.along((0.002, d - 0.22), (0.002, 0.265)) as length:
                corner(s, i, z, top, length, True)
        else:
            s.block(p.lot["finish"], 0.002, 0.22, 0.265, d + e - 0.22, z, top)
        s.select("Parties")
        if p.lot.get("corner"):
            with s.along((w - 0.002, 0.265), (w - 0.002, d - 0.22)) as length:
                corner(s, i, z, top, length)
            s.select("Parties")
        else:
            s.block(p.lot["finish"], w - 0.22, w - 0.002, 0.265, d - 0.22, z, top)
        s.block("Brick", b - 0.22, b, d - 0.22, d + e - 0.22, z, top)
        for start, end, count in [
            ((w - 0.002, d), (b, d), 1),
            ((b, d + e), (0.002, d + e), 2),
        ]:
            with s.along(start, end) as length:
                s.select("Back")
                holes = []
                if full:
                    sill = p.levels[i] + 0.87
                    light = min(1.62, top - sill - 0.45)
                    width = 1.07
                    for j in range(count):
                        x = length * (j + 0.5) / count
                        holes.append(
                            rectangle(x - width / 2, x + width / 2, sill, sill + light)
                        )
                s.prism("Brick", rectangle(0, length, z, top), 0, 0.22, holes)
                if full:
                    for j in range(count):
                        sash(
                            s,
                            length * (j + 0.5) / count,
                            sill,
                            width,
                            light,
                            j,
                            exterior=False,
                        )
    s.level = "F0"
    s.select("Under")
    s.block("Mortar", 0.002, w - 0.002, 0, d, -0.25, 0)
    s.block("Mortar", 0.002, b, d, d + e, -0.25, 0)
    if not full:
        s.block("Floor", 0.22, w - 0.22, 0.26, d - 0.22, 0, 0.12)
        s.block("Floor", 0.22, b - 0.22, d - 0.22, d + e - 0.22, 0, 0.12)
    roof(s)


def roof(s):
    p = s.plan
    w, d, h, e, b = p.w, p.depth, p.height, p.extra, p.elbow
    rise = 1.7 if len(p.levels) == 3 else 2.12
    s.level = "Roof"
    s.select("Deck")
    # The independent back wing has a parapet. The front ridge follows the street.
    s.block("Mortar", 0.02, w - 0.02, 0.02, d - 0.02, h - 0.18, h)
    s.block("Lead", 0.022, b - 0.02, d, d + e - 0.02, h - 0.18, h + 0.035)
    for x in (0.094, b - 0.094):
        s.box("Brick", x, d + e / 2, h + 0.19, 0.18, e, 0.38)
        s.box("Limestone", x, d + e / 2, h + 0.423, 0.185, e, 0.086)
    s.block("Brick", 0.19, b - 0.19, d + e - 0.2, d + e, h, h + 0.38)
    s.block(
        "Limestone", 0.19, b - 0.19, d + e - 0.21, d + e + 0.01, h + 0.38, h + 0.466
    )
    with s.along((w, 0), (w, 1)):
        for y in (0.006, w - 0.18):
            s.prism(p.lot["finish"], [(0, h), (d, h), (d / 2, h + rise)], y, y + 0.174)
        s.select("Slates")
        for a, c, za, zc in [
            (-0.20, d / 2, h, h + rise),
            (d / 2, d + 0.13, h + rise, h),
        ]:
            s.prism(
                "Slate",
                [(a, za), (c, zc), (c, zc + 0.115), (a, za + 0.115)],
                0.004,
                w - 0.004,
            )
        s.select("Coping", 0.005)
        for inset in (0.093, w - 0.093):
            s.bar(
                "Limestone",
                (-0.21, h + 0.20),
                (d / 2, h + rise + 0.2),
                inset,
                0.198,
                0.17,
            )
            s.bar(
                "Limestone",
                (d / 2, h + rise + 0.2),
                (d + 0.13, h + 0.2),
                inset,
                0.198,
                0.17,
            )
    s.select("Chimneys")
    s.rod(
        "Ridge",
        (0.01, d / 2, h + rise + 0.11),
        (w - 0.01, d / 2, h + rise + 0.11),
        0.134,
    )
    stacks = p.lot.get("front", {}).get(
        "stacks", 1 + int(p.lot["finish"] in ("Brick", "Bath"))
    )
    for j in range(stacks):
        cx = 0.39 if j == 0 else w - 0.39
        y = d * 0.46
        top = h + rise + 0.94 + j * 0.17
        mat = "BrownBrick" if p.lot["finish"] == "Bath" else "Brick"
        s.box(mat, cx, y, (h + top) / 2, 0.59, 1.31, top - h)
        for dz, width, depth in [
            (0.05, 0.722, 1.415),
            (0.192, 0.66, 1.373),
            (0.39, 0.694, 1.38),
        ]:
            s.box("Limestone", cx, y, top - dz, width, depth, 0.106)
        for k in (-1, 0, 1):
            u = y + k * 0.402
            pot = top + 0.49 + 0.11 * (k == 0)
            s.rod("Terracotta", (cx, u, top), (cx, u, pot), 0.139, 14)
            s.rod("Russet", (cx, u, pot - 0.09), (cx, u, pot + 0.03), 0.17, 14)
            s.rod("Shadow", (cx, u, pot + 0.029), (cx, u, pot + 0.034), 0.109, 14)
    count = p.lot.get("dormers", 0)
    for i in range(count):
        x = w * (i + 0.5) / count
        s.select("Dormers")
        z = h + 0.60
        s.box("Lead", x, 2.38, z + 0.597, 1.37, 2.91, 1.48)
        s.box("Slate", x, 2.40, z + 1.415, 1.58, 3.37, 0.158)
        s.box("Limestone", x, 0.869, z + 1.33, 1.50, 0.225, 0.093)
        s.box("Ivory", x, 0.87, z + 0.63, 1.20, 0.135, 1.25)
        s.box("Ink", x, 0.79, z + 0.63, 1.02, 0.04, 1.07)
        s.panel("Glazing", x - 0.51, x + 0.51, 0.765, z + 0.095, z + 1.165)
        s.box("Ivory", x, 0.74, z + 0.63, 1.08, 0.044, 0.055)
        for side in (-1, 1):
            s.box("Ivory", x + side * 0.17, 0.74, z + 0.63, 0.038, 0.045, 1.1)
        s.box("Limestone", x, 0.82, z, 1.47, 0.31, 0.16)


def corner(s, i, z, top, length, left=False):
    """The exposed end of the row gets a continuation of the shop and sashes."""
    finish = s.plan.lot["finish"]
    paint = s.plan.lot["paint"]
    if i:
        row = [
            (x, z + 0.887, 1.08, min(1.81, top - z - 1.42))
            for x in (1.775, 5.384, 9.342)
        ]
        s.select("Return")
        s.prism(
            finish,
            rectangle(0, length, z, top),
            0,
            0.218,
            [rectangle(x - a / 2, x + a / 2, sill, sill + h) for x, sill, a, h in row],
        )
        for j, (x, sill, a, h) in enumerate(row):
            sash(s, x, sill, a, h, j, exterior=False, blind=True)
        s.select("ReturnTrim", 0.003)
        s.box(finish, length / 2, -0.038, z + 0.035, length, 0.092, 0.07)
        if i == len(s.plan.levels) - 1:
            for dz, depth, thick in [
                (-0.30, 0.111, 0.084),
                (-0.21, 0.163, 0.138),
                (-0.071, 0.243, 0.134),
            ]:
                s.box(
                    "Limestone",
                    length / 2,
                    -depth / 2,
                    top + dz,
                    length + 0.32,
                    depth,
                    thick,
                )
        return
    # Left returns are authored facing outward, with the shop at the street end.
    shift = length - 4.726 if left else 0
    s.select("Return")
    s.prism(
        finish,
        rectangle(0, length, z, top),
        0,
        0.218,
        [rectangle(shift + 0.24, shift + 4.418, 0.8, 3.456)],
    )
    s.select("TeaWindow", 0.004)
    s.box(paint, shift + 2.336, -0.086, 1.98, 4.725, 0.207, 3.958)
    s.box(paint, shift + 2.336, -0.168, top - 0.28, 4.725, 0.26, 0.634)
    s.box("Lead", shift + 2.336, -0.192, top + 0.085, 4.811, 0.316, 0.122)
    s.sign(
        s.plan.lot["label"],
        shift + 2.336,
        -0.31,
        top - 0.28,
        4.13,
        0.207,
        name="Return",
    )
    for x in (shift + 0.189, shift + 4.482):
        s.box(paint, x, -0.242, 1.83, 0.24, 0.221, 3.611)
        s.box(paint, x, -0.268, 0.275, 0.371, 0.282, 0.55)
    s.select("TeaDisplay")
    s.box("Ink", shift + 2.336, -0.212, 2.123, 4.01, 0.036, 2.62)
    for k in range(10):
        x = shift + 0.39 + k * 0.431
        s.box(paint, x, -0.371, 2.144, 0.049, 0.063, 2.596)
        if k < 9:
            for j in range(2):
                s.rod(
                    ("Gold", "Terracotta", "Ivory")[k % 3],
                    (x + 0.223, -0.286, 0.854 + j * 0.553),
                    (x + 0.223, -0.286, 1.105 + j * 0.553),
                    0.079,
                    8,
                )
    for h in (0.82, 1.39, 2.065, 2.738, 3.448):
        s.box(paint, shift + 2.336, -0.315, h, 4.079, 0.189, 0.064)
    s.panel("Glazing", shift + 0.389, shift + 4.279, -0.374, 0.818, 3.456)
    s.select("ReturnDoor", 0.005)
    x = 2.27 if left else length - 2.27
    s.box(paint, x, -0.041, 1.21, 1.359, 0.132, 2.42)
    for h in (0.629, 1.761):
        for side in (-1, 1):
            s.box(paint, x + side * 0.274, -0.126, h, 0.442, 0.071, 0.86)
    s.rod("Brass", (x + 0.441, -0.201, 1.086), (x + 0.441, -0.11, 1.086), 0.062, 10)
    s.box("Limestone", x, -0.035, 2.513, 1.692, 0.339, 0.178)
