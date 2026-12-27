"""Small reusable room kits with deterministic stock, lighting and clear routes."""

from math import pi, sin, cos
from random import Random


def pendant(s, x, y, ceiling, height, power):
    s.select("Lamps")
    s.rod("Brass", (x, y, ceiling - 0.054), (x, y, ceiling), 0.103)
    s.rod("Iron", (x, y, height + 0.18), (x, y, ceiling - 0.054), 0.013, 8)
    s.turned(
        "Brass",
        x,
        y,
        [
            (height + 0.09, 0.169),
            (height + 0.145, 0.116),
            (height + 0.17, 0.041),
            (height + 0.231, 0.036),
        ],
        16,
    )
    s.turned(
        "Light",
        x,
        y,
        [
            (height - 0.142, 0.047),
            (height - 0.112, 0.124),
            (height, 0.174),
            (height + 0.096, 0.163),
        ],
        16,
    )
    s.rod("Brass", (x, y, height - 0.165), (x, y, height - 0.135), 0.048)
    s.light(x, y, height - 0.238, power, 0.24)


def case(s, x, y, z, w, rows=5, stock="books", finish="Mahogany"):
    """Open front faces local negative Y. Group stock separately from the joinery."""
    h = 0.235 + 0.361 * rows
    s.select("Cabinets", 0.005)
    s.box(finish, x, y + 0.147, z + h / 2, w, 0.033, h)
    for sign in (-1, 1):
        s.box(finish, x + sign * (w / 2 - 0.022), y, z + h / 2, 0.044, 0.33, h)
        s.box(finish, x + sign * (w / 2 - 0.03), y - 0.177, z + h / 2, 0.067, 0.042, h)
    for i in range(rows + 1):
        s.box(finish, x, y, z + 0.142 + 0.361 * i, w - 0.05, 0.326, 0.032)
    s.box(finish, x, y, z + 0.066, w, 0.37, 0.132)
    s.box(finish, x, y, z + h - 0.059, w + 0.065, 0.413, 0.094)
    s.box("Oak", x, y - 0.146, z + h, w + 0.106, 0.16, 0.031)
    rng = Random(f"{s.level}-{x}-{y}-{w}")
    if getattr(s, "detail", None) and stock == "books":
        from .detail.books import shelves

        return shelves(s, x, y, z, w, rows, rng)
    s.select("Stock")
    for row in range(rows):
        bottom = z + 0.158 + row * 0.361
        if stock == "boxes":
            n = max(1, round(w / 0.42))
            for j in range(n):
                u = x + ((j + 0.5) / n - 0.5) * (w - 0.114)
                hue = rng.choice(["Cream", "Limestone", "Mortar", "Teal"])
                s.box(hue, u, y - 0.02, bottom + 0.135, (w - 0.18) / n, 0.274, 0.261)
                s.box(hue, u, y - 0.02, bottom + 0.27, (w - 0.148) / n, 0.302, 0.038)
                s.box("Paper", u, y - 0.16, bottom + 0.143, 0.14, 0.012, 0.066)
            continue
        left = x - w / 2 + 0.065
        while left < x + w / 2 - 0.151:
            thick = rng.uniform(0.028, 0.075)
            mat = rng.choice(
                [
                    "Russet",
                    "Teal",
                    "Olive",
                    "Forest",
                    "Ivory",
                    "Claret",
                    "Ochre",
                    "Mahogany",
                    "Marine",
                ]
            )
            height = rng.uniform(0.195, 0.31)
            back = y - rng.uniform(0.092, 0.149)
            s.box(
                mat,
                left + thick / 2,
                back + 0.109,
                bottom + height / 2,
                thick,
                0.218,
                height,
            )
            if rng.random() < 0.54:
                for dz in (0.042, height * 0.779):
                    s.box(
                        "Gold",
                        left + thick / 2,
                        back - 0.002,
                        bottom + dz,
                        thick * 0.92,
                        0.004,
                        0.008,
                    )
            left += thick + 0.003


def table(s, x, y, z, w, d, h=0.76, finish="Oak"):
    s.select("Tables", 0.007)
    s.box(finish, x, y, z + h - 0.03, w, d, 0.06)
    s.box(finish, x, y, z + h - 0.09, w - 0.087, d - 0.087, 0.063)
    for sign in (-1, 1):
        for t in (-1, 1):
            s.box(
                "Mahogany",
                x + sign * (w / 2 - 0.083),
                y + t * (d / 2 - 0.083),
                z + (h - 0.11) / 2,
                0.083,
                0.083,
                h - 0.11,
            )


def chair(s, x, y, z, facing=1, mat="Forest"):
    s.select("Chairs", 0.008)
    for a in (-1, 1):
        for b in (-1, 1):
            h = 0.455 if b == facing else 0.931
            s.box("Oak", x + 0.188 * a, y + 0.187 * b, z + h / 2, 0.047, 0.048, h)
    s.box(mat, x, y, z + 0.449, 0.46, 0.442, 0.092)
    for h in (0.699, 0.801, 0.897):
        s.box("Oak", x, y - facing * 0.19, z + h, 0.413, 0.056, 0.076)


def rug(s, x, y, z, w, d, mat="Rug"):
    if getattr(s, "detail", None):
        from .detail.cloth import rug as upgraded

        return upgraded(s, x, y, z, w, d, mat)
    s.select("Rugs")
    for j, (offset, material) in enumerate(
        [
            (0, mat),
            (0.052, "Ochre"),
            (0.087, "Linen"),
            (0.124, mat),
            (0.21, "Ochre"),
            (0.228, mat),
        ]
    ):
        s.box(
            material,
            x,
            y,
            z + 0.004 + j * 0.0017,
            w - offset * 2,
            d - offset * 2,
            0.008,
        )
    for i in range(5):
        for a in (-1, 1):
            u = x + w * (i - 2) / 6
            v = y + a * (d * 0.5 - 0.164)
            s.box("Linen", u, v, z + 0.018, 0.062, 0.059, 0.004)


def plant(s, x, y, z, size=1):
    if getattr(s, "detail", None):
        from .detail.decor import plant as upgraded

        return upgraded(s, x, y, z, size)
    s.select("Plants")
    s.turned(
        "Terracotta",
        x,
        y,
        [
            (z, 0.108 * size),
            (z + 0.21 * size, 0.154 * size),
            (z + 0.25 * size, 0.159 * size),
        ],
        12,
    )
    s.rod("Ink", (x, y, z + 0.243 * size), (x, y, z + 0.257 * size), 0.139 * size)
    for i in range(8):
        u, v = cos(i * pi * 0.75), sin(i * pi * 0.75)
        h = (0.46 + (i % 3) * 0.153) * size
        end = (x + u * 0.16 * size, y + v * 0.16 * size, z + h)
        s.rod("Forest", (x, y, z + 0.22 * size), end, 0.008 * size, 5)
        s.oval(
            "Leaf" if i % 2 else "Plants",
            *end,
            0.062 * size,
            0.064 * size,
            0.134 * size,
            7,
        )


def framed(s, x, y, z, w, h, accent):
    """A small abstract print. Mount with its face towards local -Y."""
    if getattr(s, "detail", None):
        from .detail.decor import framed as upgraded

        return upgraded(s, x, y, z, w, h, accent)
    s.select("Art")
    for layer, (mat, f) in enumerate(
        [("Mahogany", 1), ("Gold", 0.92), ("Paper", 0.90), ("Felt", 0.79)]
    ):
        s.box(mat, x, y - layer * 0.008, z, w * f, 0.029, h * f)
    s.panel(accent, x - 0.39 * w, x + 0.39 * w, y - 0.042, z - 0.389 * h, z - 0.083 * h)
    s.rod(
        "Cream",
        (x + w * 0.164, y - 0.049, z + h * 0.139),
        (x + w * 0.164, y - 0.041, z + h * 0.139),
        min(w, h) * 0.132,
        20,
    )
    s.mesh(
        "Forest",
        [
            (x - w * 0.388, y - 0.047, z - h * 0.314),
            (x + w * 0.39, y - 0.047, z - h * 0.314),
            (x - w * 0.146, y - 0.047, z + h * 0.128),
        ],
        [(0, 1, 2)],
    )


def bed(s, x, y, z, w=1.61):
    s.select("Beds", 0.021)
    s.box("Oak", x, y, z + 0.208, w + 0.1, 2.073, 0.358)
    s.box("Mahogany", x, y + 0.992, z + 0.63, w + 0.136, 0.104, 1.26)
    s.box("Felt", x, y + 0.929, z + 0.79, w - 0.046, 0.064, 0.713)
    s.box("Linen", x, y - 0.04, z + 0.472, w, 1.982, 0.244)
    s.box("Sage", x, y - 0.301, z + 0.61, w + 0.055, 1.54, 0.15)
    s.box("Rug", x, y - 0.789, z + 0.683, w + 0.083, 0.43, 0.065)
    for u in (-1, 1):
        s.oval(
            "Paper", x + u * w * 0.238, y + 0.64, z + 0.672, w * 0.23, 0.237, 0.104, 16
        )


def sofa(s, x, y, z):
    if getattr(s, "detail", None):
        from .detail.cloth import sofa as upgraded

        return upgraded(s, x, y, z)
    s.select("Cushions", 0.039)
    s.box("Forest", x, y, z + 0.226, 2.35, 0.86, 0.27)
    for a in (-1, 0, 1):
        s.box("Felt", x + a * 0.691, y - 0.056, z + 0.42, 0.67, 0.67, 0.166)
        s.box("Felt", x + a * 0.687, y + 0.287, z + 0.641, 0.679, 0.231, 0.722)
    for a in (-1, 1):
        s.box("Forest", x + a * 1.104, y, z + 0.471, 0.18, 0.85, 0.474)
        s.oval("Ochre", x + a * 0.771, y + 0.056, z + 0.683, 0.227, 0.162, 0.232, 12)


def washroom(s, x, y, z, w, d):
    s.select("Porcelain", 0.014)
    s.box("Tile", x + w / 2, y + d / 2, z + 0.009, w, d, 0.018)
    s.box("Sage", x + 0.369, y + 0.563, z + 0.409, 0.648, 0.99, 0.788)
    s.box("Tile", x + 0.369, y + 0.563, z + 0.871, 0.679, 1.02, 0.147)
    s.oval("Glazing", x + 0.35, y + 0.563, z + 0.949, 0.245, 0.35, 0.024)
    s.box("Tile", x + 0.391, y + d - 0.471, z + 0.42, 0.21, 0.537, 0.822)
    s.oval("Tile", x + 0.656, y + d - 0.46, z + 0.257, 0.395, 0.243, 0.233)
    s.oval("Ivory", x + 0.714, y + d - 0.46, z + 0.463, 0.324, 0.236, 0.065)
    s.select("Taps")
    s.rod(
        "Brass",
        (x + 0.133, y + 0.53, z + 0.923),
        (x + 0.133, y + 0.53, z + 1.23),
        0.022,
    )
    s.rod(
        "Brass", (x + 0.133, y + 0.53, z + 1.22), (x + 0.318, y + 0.53, z + 1.22), 0.022
    )
    with s.along((x, y), (x, y + 1)):
        s.rod("Brass", (0.56, -0.04, z + 1.53), (0.56, -0.004, z + 1.53), 0.38, 24)
        s.rod("Glazing", (0.56, -0.046, z + 1.53), (0.56, -0.04, z + 1.53), 0.346, 24)


def bookshop(s, z, top):
    p = s.plan
    x = p.stair_x
    # Shelves along each long wall. Stock uses the same procedural kit as the library.
    with s.along((0.22, 0), (0.22, 1)):
        for y in (2.151, 3.485, 4.819, 6.153, 7.487):
            case(s, y, -0.178, z, 1.266, 7)
    with s.along((x - 0.06, 8.5), (x - 0.06, 7.5)):
        for t in (0.86, 2.248):
            case(s, t, -0.177, z, 1.314, 7, finish="Forest")
    case(s, 1.74, 8.404, z, min(2.084, 2 * (x - 3.18)), 7, finish="Forest")
    rug(s, 2.419, 4.77, z, 3.344, 6.64)
    table(s, 2.309, 4.534, z + 0.02, 1.034, 1.585)
    if getattr(s, "detail", None):
        from .detail.books import piles

        piles(s, z)
    else:
        for j, material in enumerate(
            ("Rug", "Navy", "Olive", "Terracotta", "Felt", "Claret")
        ):
            x0 = 2.078 + (j % 2) * 0.471
            y0 = 4.048 + (j // 2) * 0.48
            for k in range(4 - j % 3):
                s.box(material, x0, y0, z + 0.808 + k * 0.057, 0.285, 0.339, 0.052)
                s.box(
                    "Paper", x0, y0 - 0.011, z + 0.808 + k * 0.057, 0.256, 0.33, 0.041
                )
    s.select("Counter", 0.006)
    u = 3.49
    s.box("Marine", u, 2.877, z + 0.52, 0.651, 1.428, 1.034)
    s.box("Oak", u, 2.877, z + 1.057, 0.784, 1.555, 0.082)
    for h in (0.18, 0.855):
        s.box("Brass", u - 0.341, 2.877, z + h, 0.034, 1.43, 0.037)
    for j, (width, depth, h) in enumerate(
        [(0.353, 0.467, 0.167), (0.255, 0.416, 0.212), (0.183, 0.401, 0.118)]
    ):
        s.box(
            "Brass" if j else "Mahogany",
            u + j * 0.041,
            2.918,
            z + 1.19 + j * 0.153,
            width,
            depth,
            h,
        )
    s.box("Ink", u - 0.025, 2.918, z + 1.51, 0.018, 0.321, 0.079)
    for yy in (1.84, 4.48, 7.123):
        pendant(s, 2.252, yy, top, z + 2.795, 66)
    plant(s, 4.786, 1.07, z, 1.25)
    with s.along((x + 0.06, 0), (x + 0.06, 1)):
        framed(s, 3.17, -0.021, z + 1.62, 1.17, 0.805, "Rug")


def fit_out(s, i, z, top):
    p = s.plan
    d, w, c, x = p.depth, p.w, p.inner, p.stair_x
    finishes(s, i, z, top)
    if not i:
        if p.through_shop:
            from .interior_trade import furnish_shop

            furnish_shop(s, z, top)
        else:
            bookshop(s, z, top)
            detail_shop(s, z)
            if getattr(s, "detail", None):
                from .detail.decor import shop

                shop(s, z, top)
        with s.along((w - 0.302, d - 0.325), (w - 1.3, d - 0.325)):
            washroom(s, 0, 0, z, w - x - 0.464, d - 9.234)
        with s.along((0.22, 0), (0.22, 1)):
            case(s, 10.122, -0.18, z, 2.349, 5, "boxes")
    else:
        washroom(s, 0.243, 6.06, z, c - 0.331, 2.57)
        pendant(s, w * 0.532, 1.596, top, min(z + 2.4, top - 0.257), 62)
        if i == 1:
            rug(s, 1.799, 1.554, z, 2.73, 2.02, "Felt")
            # A fully open door and its projecting handle need 1.35 m to the
            # left of the stair wall. Keep the sofa against the far wall.
            sofa(s, min(1.753, x - 2.554), 2.528, z + 0.02)
            table(s, 1.792, 1.434, z + 0.02, 1.25, 0.601, 0.427)
            framed(s, 1.773, 3.031, z + 1.618, 1.368, 0.83, "Rug")
            if getattr(s, "detail", None):
                from .detail.decor import sitting

                sitting(s, z)
            case(s, w - 1.49, 2.879, z, 1.796, 5)
            plant(s, w - 0.812, 0.862, z, 1.2)
            s.select("Piano", 0.007)
            s.box("Ink", 1.563, 5.633, z + 0.666, 1.565, 0.446, 1.31)
            s.box("Mahogany", 1.563, 5.329, z + 0.78, 1.535, 0.354, 0.152)
            for k in range(44):
                s.box(
                    "Linen", 0.866 + k * 0.0324, 5.267, z + 0.865, 0.029, 0.209, 0.029
                )
                if k % 7 not in (2, 6):
                    s.box(
                        "Iron",
                        0.881 + k * 0.0324,
                        5.307,
                        z + 0.898,
                        0.018,
                        0.143,
                        0.052,
                    )
            table(s, min(1.315, c - 1.42), 4.726, z, 0.621, 0.326, 0.442, "Mahogany")
        elif i == 2:
            rug(s, 1.781, 1.679, z, 2.719, 2.384)
            bed(s, 1.732, 1.955, z + 0.022)
            # The right-hand bedside table must clear the hinge at stair_x
            # minus 1.246 m. Mirror it across the bed on narrow lots.
            side = 2.826 if x >= 4.42 else 0.625
            table(s, side, 2.649, z + 0.023, 0.441, 0.636, 0.52)
            plant(s, side, 2.628, z + 0.543, 0.652)
            case(s, w - 1.46, 2.855, z, 1.758, 5, "boxes")
            with s.along((0.22, 0), (0.22, 1)):
                case(s, 4.46, -0.18, z, 2.203, 6, "boxes", finish="Oak")
        else:
            desk = min(1.736, x - 2.454)
            table(s, desk, 2.393, z, 2.126, 0.985)
            chair(s, desk, 1.59, z)
            case(s, w - 1.462, 2.796, z, 1.894, 5)
            framed(s, 1.696, 3.032, z + 1.557, 1.521, 1.143, "Ochre")
            easel(s, w - 1.446, 1.298, z)
            plant(s, w - 2.136, 2.199, z, 1.394)
            table(s, 0.931, 4.486, z, 0.869, 1.845)
            s.select("Press")
            for u in (0.68, 1.224):
                s.rod("Iron", (u, 4.388, z + 0.743), (u, 4.388, z + 1.511), 0.041)
            s.box("Iron", 0.947, 4.388, z + 1.497, 0.766, 0.456, 0.129)
            s.box("Ink", 0.947, 4.388, z + 1.119, 0.574, 0.524, 0.081)
        if i == 1:
            rug(s, 1.694, 10.121, z, 2.247, 2.193, "Sage")
            table(s, 1.513, 10.06, z + 0.02, 1.649, 0.844)
            for sign in (-1, 1):
                for a in (-1, 1):
                    chair(s, 1.514 + 0.407 * a, 10.06 - 0.65 * sign, z + 0.02, sign)
            kitchen(s, z)
        else:
            bed(s, w - 1.668, d - 1.331, z)
            framed(s, w - 1.621, 8.806, z + 1.47, 1.328, 0.744, "Rug")
            case(s, 1.025, d - 0.474, z, 1.194, 4, "boxes")
    if not i and p.through_shop:
        from .interior_trade import workroom

        workroom(s, z)
    elif i != 1:
        with s.along((0.22, 0), (0.22, 1)):
            case(
                s,
                d + p.extra * 0.53,
                -0.18,
                z,
                min(2.012, p.extra - 0.96),
                5,
                "books" if i == 2 else "boxes",
            )
        center = d + 0.54 * p.extra
        length = min(1.97, p.extra - 1.25)
        table(s, p.elbow - 0.996, center, z, 0.924, length)
        chair(s, p.elbow - 1.23, center - length * 0.5 - 0.258, z)
        if i == 2:
            # Low case below the rear windows.
            case(s, 1.45, d + p.extra - 0.56, z, 1.355, 1)
    if i:
        for xx, yy in ((1.541, 4.539), (1.541, 7.23), (x - 0.75, 6.163)):
            pendant(s, xx, yy, top, min(z + 2.42, top - 0.26), 26)
    pendant(s, 2.386, d + 1.783, top, min(z + 2.37, top - 0.254), 54)
    pendant(s, 3.312, 10.079, top, min(z + 2.391, top - 0.254), 63)
    pendant(s, w - 1.402, 3.661, top, min(z + 2.438, top - 0.254), 46)
    if i < len(p.stairs):
        s.select("Sconce")
        for u in (w - 1.07, w - 1.88):
            mid = (z + p.levels[i + 1]) / 2
            s.box("Brass", u, 8.585, mid + 1.75, 0.189, 0.142, 0.332)
            s.oval("Light", u, 8.48, mid + 1.821, 0.103, 0.117, 0.157)
            s.light(u, 8.295, mid + 1.772, 14, 0.21)


def finishes(s, i, z, top):
    p = s.plan
    side = "Stucco" if i else "Sage"
    w = p.w
    s.select("LiningSides")
    for x, end in ((0.225, p.depth + p.extra - 0.22), (w - 0.225, p.depth - 0.22)):
        s.select("LiningSides" if x > w / 2 else "LiningLeft")
        s.box(side, x, (end + 0.265) / 2, (z + top) / 2, 0.012, end - 0.265, top - z)
        if x > w / 2 and i < len(p.stairs):
            # The side of the open stair has no slab edge to hide the party wall.
            s.block("Ivory", x - 0.007, x + 0.006, 4.74, 8.66, top, p.levels[i + 1])
        for h, t in ((z + 0.087, 0.174), (top - 0.08, 0.16)):
            s.box("Ivory", x, (end + 0.265) / 2, h, 0.058, end - 0.265, t)
        if i:
            s.box("Ivory", x, (end + 0.265) / 2, z + 0.936, 0.042, end - 0.265, 0.046)
    if not i:
        return
    from .geometry import rectangle

    s.select("Lining")
    openings = p.lot["floors"][i - 1]
    s.prism(
        "Plaster",
        rectangle(0.224, w - 0.224, z, top),
        0.264,
        0.288,
        [rectangle(x - a / 2, x + a / 2, sill, sill + h) for x, sill, a, h in openings],
    )
    s.box("Ivory", w / 2, 0.29, z + 0.08, w - 0.44, 0.042, 0.16)
    s.box("Ivory", w / 2, 0.293, top - 0.073, w - 0.44, 0.058, 0.146)
    for x, sill, a, h in openings:
        s.select("InsideTrim", 0.004)
        s.box("Ivory", x, 0.263, sill - 0.038, a + 0.288, 0.251, 0.077)
        s.box("Ivory", x, 0.262, sill + h + 0.047, a + 0.207, 0.124, 0.088)
        for sign in (-1, 1):
            s.box(
                "Ivory",
                x + sign * (a + 0.06) / 2,
                0.261,
                sill + 0.5 * h,
                0.068,
                0.134,
                h,
            )
        s.select("Textiles")
        high = min(top - 0.092, sill + h + 0.17)
        s.rod(
            "Brass",
            (x - a * 0.5 - 0.239, 0.401, high),
            (x + a * 0.5 + 0.239, 0.401, high),
            0.026,
        )
        for sign in (-1, 1):
            u = x + sign * (a * 0.5 + 0.175)
            s.rod("Brass", (u, 0.277, high), (u, 0.402, high), 0.024)
            if getattr(s, "detail", None):
                from .detail.cloth import drapes

                drapes(s, x, 0.401, sill + 0.014, high - 0.037, a, sign)
                continue
            for k in range(5):
                left = x + sign * (a * 0.5 - 0.054 + k * 0.044)
                y = 0.396 + (-1) ** k * 0.014
                s.rod(
                    ("Curtain", "Linen", "Sage", "Linen")[i],
                    (left, y, sill + 0.047),
                    (left, y, high - 0.037),
                    0.037,
                    8,
                )
                s.rod(
                    "Gold", (left, y, high - 0.044), (left, y, high + 0.022), 0.018, 6
                )
    with s.along((0.222, 0), (0.222, 1)):
        if i == 1 and getattr(s, "detail", None):
            from .detail.decor import gallery

            gallery(s, z)
        elif i == 1:
            s.select("WallClock")
            s.rod(
                "Mahogany", (1.62, -0.09, z + 1.59), (1.62, -0.025, z + 1.59), 0.332, 32
            )
            s.rod("Ivory", (1.62, -0.1, z + 1.59), (1.62, -0.089, z + 1.59), 0.277, 32)
            for k in range(12):
                a = k * pi / 6
                s.box(
                    "Ink",
                    1.62 + sin(a) * 0.232,
                    -0.11,
                    z + 1.59 + cos(a) * 0.232,
                    0.026,
                    0.015,
                    0.029,
                )
            s.bar("Ink", (1.62, z + 1.59), (1.7, z + 1.779), -0.114, 0.019, 0.016)
            s.bar("Ink", (1.62, z + 1.59), (1.498, z + 1.542), -0.113, 0.022, 0.021)
        else:
            framed(
                s, 1.676, -0.033, z + 1.6, 0.918, 0.942, "Ochre" if i == 2 else "Rug"
            )


def detail_shop(s, z):
    x = s.plan.stair_x
    with s.along((x - 0.068, 5.732), (x - 0.068, 5.12)):
        framed(s, 2.573, -0.025, z + 2.04, 1.293, 1.313, "Velvet")
    s.select("Register")
    for col in range(8):
        for row in range(3):
            u = 3.391 + row * 0.046
            v = 2.785 + col * 0.039
            dz = z + 1.285 + row * 0.037
            s.rod("Ink", (u, v, dz - 0.062), (u, v, dz), 0.009, 6)
            s.rod(
                "Linen" if col != 7 else "Velvet",
                (u, v, dz),
                (u, v, dz + 0.018),
                0.016,
                8,
            )
    s.box("Gold", 3.301, 2.92, z + 1.191, 0.025, 0.243, 0.027)
    for j in range(3):
        s.box("Paper", 3.452, 2.821 + 0.083 * j, z + 1.507, 0.017, 0.041, 0.046)
    plant(s, 3.546, 2.293, z + 1.103, 0.69)


def easel(s, x, y, z):
    s.select("Easel")
    for sign in (-1, 1):
        s.bar(
            "Oak", (x + sign * 0.546, z), (x + sign * 0.207, z + 1.875), y, 0.065, 0.07
        )
    s.box("Oak", x, y, z + 1.045, 0.076, 0.073, 2.09)
    s.box("Oak", x, y - 0.077, z + 0.628, 1.041, 0.234, 0.054)
    s.rod("Oak", (x, y, z + 1.47), (x, y + 0.647, z), 0.037, 8)
    framed(s, x, y - 0.078, z + 1.161, 0.934, 1.032, "Ochre")


def kitchen(s, z):
    p = s.plan
    d = p.depth
    span = p.extra - 0.525
    count = max(4, round(span / 0.67))
    pitch = span / count
    # Size cabinets and worktop to the available wall. The two zones below
    # contain a real inset sink and a hob with a removable enamel casserole.
    for j in range(count):
        y = d + 0.132 + (j + 0.5) * pitch
        s.select("Kitchen", 0.005)
        s.box("Ink", 0.644, y, z + 0.059, 0.649, pitch - 0.01, 0.118)
        s.box("Forest", 0.649, y, z + 0.489, 0.72, pitch - 0.004, 0.754)
        for k in (-1, 1):
            v = y + k * pitch * 0.247
            s.box("Sage", 1.022, v, z + 0.456, 0.028, pitch * 0.469, 0.631)
            s.box("Forest", 1.044, v, z + 0.456, 0.021, pitch * 0.469 - 0.058, 0.555)
            s.box("Brass", 1.071, y + k * 0.057, z + 0.693, 0.042, 0.029, 0.105)
        if j == count - 2:
            for a in (-1, 1):
                s.box("Tile", 0.666 + a * 0.31, y, z + 0.895, 0.16, pitch, 0.062)
                s.box(
                    "Tile",
                    0.666,
                    y + a * (pitch / 2 - 0.034),
                    z + 0.895,
                    0.47,
                    0.068,
                    0.062,
                )
            s.box("Zinc", 0.666, y, z + 0.867, 0.502, pitch - 0.079, 0.012)
            s.rod("Brass", (0.39, y, z + 0.917), (0.39, y, z + 1.246), 0.022)
            s.rod("Brass", (0.39, y, z + 1.24), (0.64, y, z + 1.24), 0.021)
            s.rod("Brass", (0.64, y, z + 1.16), (0.64, y, z + 1.254), 0.023)
        else:
            s.box("Tile", 0.666, y, z + 0.895, 0.78, pitch, 0.062)
        if j == 1:
            s.box("Ink", 0.667, y, z + 0.932, 0.61, pitch - 0.04, 0.029)
            for a in (-1, 1):
                for b in (-1, 1):
                    u = 0.667 + a * 0.147
                    v = y + b * pitch * 0.221
                    s.rod(
                        "Zinc",
                        (u, v, z + 0.944),
                        (u, v, z + 0.959),
                        min(0.12, pitch * 0.183),
                        16,
                    )
            s.turned(
                "Oxide",
                0.774,
                y,
                [
                    (z + 0.959, 0.114),
                    (z + 0.982, 0.143),
                    (z + 1.092, 0.143),
                    (z + 1.107, 0.145),
                ],
                16,
            )
            s.turned(
                "Red",
                0.774,
                y,
                [(z + 1.107, 0.146), (z + 1.132, 0.125), (z + 1.146, 0.045)],
                16,
            )
            s.rod("Iron", (0.774, y, z + 1.141), (0.774, y, z + 1.174), 0.026)
            for a in (-1, 1):
                s.box("Iron", 0.774, y + a * 0.169, z + 1.061, 0.132, 0.068, 0.027)
    start = d + 0.132
    s.select("Splash")
    tiles = round(span / 0.196)
    for k in range(5):
        for j in range(tiles):
            s.box(
                "Tile" if (k + j) % 5 else "Mint",
                0.254,
                start + span * (j + 0.5) / tiles,
                z + 0.984 + k * 0.11,
                0.03,
                span / tiles - 0.004,
                0.106,
            )
    rng = Random("preserves")
    s.select("Shelf")
    for k in range(2):
        h = z + 1.515 + k * 0.365
        s.box("Oak", 0.383, start + span / 2, h, 0.307, span, 0.052)
        for a in (-1, 1):
            s.box(
                "Brass",
                0.274,
                start + span / 2 + a * span * 0.404,
                h - 0.126,
                0.039,
                0.037,
                0.237,
            )
            s.rod(
                "Brass",
                (0.498, start + span / 2 + a * span * 0.404, h - 0.01),
                (0.274, start + span / 2 + a * span * 0.404, h - 0.227),
                0.015,
            )
        for j in range(round(span / 0.248)):
            if rng.random() < 0.25:
                continue
            base = h + 0.026
            top = base + rng.uniform(0.122, 0.235)
            v = start + 0.147 + 0.245 * j
            rad = rng.uniform(0.054, 0.083)
            s.turned(
                rng.choice(["Ivory", "Russet", "Teal", "Olive", "Ochre"]),
                0.412,
                v,
                [
                    (base, rad - 0.012),
                    (base + 0.013, rad),
                    (top - 0.03, rad),
                    (top, rad - 0.012),
                ],
            )
            s.rod("Brass", (0.412, v, top), (0.412, v, top + 0.018), rad - 0.008)
            s.box("Paper", 0.413 + rad, v, base + 0.073, 0.008, 0.068, 0.061)
    table(
        s,
        p.elbow - 0.854,
        d + 0.475 * p.extra,
        z,
        0.65,
        min(2.16, p.extra - 0.933),
        0.914,
    )
    plant(s, p.elbow - 0.854, d + 0.48 * p.extra + 0.573, z + 0.914, 0.86)
