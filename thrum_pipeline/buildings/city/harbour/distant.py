"""Use the measured wall and cap silhouettes in the distant street mesh."""

import numpy as np


def shoulders(atlas, p, uv, tiles):
    from .gables import outline

    x = p.offset
    y = x + p.w
    e = p.height
    z = e + p.rise + 0.08
    d = p.depth
    for (a, left), (b, right) in zip(outline(p), outline(p)[1:]):
        if b - a < 0.00017 or max(left, right) <= e:
            continue
        band = [(x + a, -0.01, e), (x + b, -0.01, e)]
        if right > e:
            band.append((x + b, -0.01, right))
        if left > e:
            band.append((x + a, -0.01, left))
        atlas.face(band, uv=uv(band))
    cx = (x + y) / 2
    nose = 1.23 if p.lot["attic"] else 0.336
    front = (cx, min(d * 0.481, nose + p.w * 0.44), z)
    back = (cx, d, z)
    a, b, c, f = (x, 0, e), (y, 0, e), (y, d, e), (x, d, e)
    atlas.face([a, b, front], (160, 77, 43))
    atlas.face([a, front, back, f], (128, 61, 41), tiles)
    atlas.face([b, c, back, front], (128, 61, 41), tiles)
    atlas.face([f, back, c], (108, 75, 63))
    u = cx + min(1, p.w * 0.168) * (-1 if p.index % 2 else 1)
    v = d * (0.49 + 0.107 * (p.index % 3))
    atlas.walls(
        u - 0.34, u + 0.34, v - 0.32, v + 0.32, z - 2.27, z + 0.49, (104, 66, 55)
    )
    atlas.walls(
        u - 0.412, u + 0.412, v - 0.402, v + 0.402, z + 0.46, z + 0.585, (192, 178, 143)
    )
    for k in (-1, 1):
        a = u + k * 0.181
        atlas.walls(
            a - 0.132,
            a + 0.132,
            v - 0.132,
            v + 0.132,
            z + 0.56,
            z + 0.962,
            (143, 63, 38),
        )


def shells(atlas, p, width, height, tiles):
    x = p.offset
    y = x + p.w
    d, e = p.depth, p.height
    tile = (172, 83, 56)
    copper = (46, 77, 74)
    limestone = (204, 175, 148)
    z = e + p.rise + 0.18

    def uv(pts):
        return np.array([[u / width, 1 - v / height] for u, _, v in pts]) * atlas.front

    if p.georgian:
        from .georgian import distant

        return distant(atlas, p, tiles)
    if p.canal and p.lot["gable"]:
        return shoulders(atlas, p, uv, tiles)
    a, b, c, f = (x, 0, e), (y, 0, e), (y, d, e), (x, d, e)
    left, right = (x, d * 0.5, z), (y, d * 0.5, z)
    atlas.face([a, b, right, left], tile, tiles)
    atlas.face([c, f, left, right], tile, tiles)
    atlas.face([a, left, f], limestone)
    atlas.face([b, c, right], limestone)
    if g := p.lot["gable"]:
        center = x + g["center"]
        span = g["span"] * 0.5
        ridge = g["apex"] + 0.08
        u, v, w = (
            (center - span, -0.012, e),
            (center + span, -0.012, e),
            (center, -0.012, ridge),
        )
        atlas.face([u, v, w], uv=uv([u, v, w]))
        a, b, c = [(q, d * 0.42, r) for q, t, r in (u, v, w)]
        atlas.face([u, w, c, a], tile)
        atlas.face([w, v, b, c], tile)
    for dx in p.lot["dormers"]:
        cx = x + dx
        t = e + 1.93
        span = 0.585
        pane = uv(
            [
                (a, 0, b)
                for a, b in [
                    (cx - span, e + 0.49),
                    (cx + span, e + 0.49),
                    (cx + span, t),
                    (cx - span, t),
                ]
            ]
        )
        atlas.walls(cx - span, cx + span, 0.573, 3.35, e + 0.48, t, copper, pane)
        atlas.walls(cx - 0.62, cx + 0.62, 0.49, 3.35, t, t + 0.116, copper)
    u = p.offset + (1.09 if p.index % 2 == 0 else p.w - 1.11)
    v = d * 0.5 - 1.17
    atlas.walls(u - 0.4, u + 0.4, v - 0.4, v + 0.4, z - 1.55, z + 1.17, tile)
    atlas.walls(
        u - 0.462, u + 0.462, v - 0.462, v + 0.462, z + 1.17, z + 1.35, limestone
    )
    for n in (-1, 1):
        cx = u + n * 0.192
        atlas.walls(
            cx - 0.124, cx + 0.124, v - 0.124, v + 0.124, z + 1.35, z + 1.83, tile
        )


def foreshore(atlas, w, widths, canal=False):
    from .quay import umbrellas

    atlas.walls(0, w, -9.6, 0, -1.96, 0, (165, 155, 142))
    atlas.walls(0, w, -9.73, -9.6, -2.14, -0.186, (94, 70, 51))
    atlas.walls(0, w, -36, -9.48, -1.98, -1.34, (47, 91, 92))
    for k in range(round(w / 1.26)):
        x = (k + 0.5) * w / round(w / 1.26)
        atlas.walls(x - 0.101, x + 0.101, -9.89, -9.61, -2.01, -0.081, (87, 64, 48))
    if canal:
        from ..neighbourhood import tree_proxies
        from .quay import plantings

        tree_proxies(atlas, plantings(w))
    for x, y, r, colour in [] if canal else umbrellas(widths):
        atlas.walls(x - 0.041, x + 0.041, y - 0.041, y + 0.041, 0, 2.4, (77, 54, 30))
        mat = (240, 216, 171) if colour == "Paper" else (160, 96, 60)
        ring = [
            (x + r * np.cos(k * np.pi * 0.25), y + r * np.sin(k * np.pi * 0.25), 2.28)
            for k in range(8)
        ]
        for a, b in zip(ring, ring[1:] + ring[:1]):
            atlas.face([a, b, (x, y, 2.83)], mat)
    # Hull, deck, mast and boom preserve the silhouette at district distance.
    from .craft import moorings, breadth, sheer

    for x, y, length, colour, tall in moorings(w, canal):
        tint = dict(Pine=(32, 78, 62), Navy=(42, 62, 86), Oxide=(146, 64, 43))[colour]
        beam = 0.119 * length if tall else 0.84
        level = -1.34 + (0.81 if tall else 0.43)

        def section(t):
            dx = x + t * length * 0.5
            r = beam * breadth(t)
            z = level + sheer(t)
            return [
                (dx, y - r * 0.79, -1.63),
                (dx, y - r, z),
                (dx, y + r, z),
                (dx, y + r * 0.79, -1.63),
            ]

        a = section(-1)
        atlas.face(a, tint)
        for t in (-0.62, -0.09, 0.45, 0.77, 0.989):
            b = section(t)
            for i, mat in enumerate((tint, (164, 122, 82), tint)):
                atlas.face([a[i], b[i], b[i + 1], a[i + 1]], mat)
            a = b
        atlas.face(a[::-1], tint)
        if tall:
            wood = (120, 82, 60)
            u = x + length * 0.093
            atlas.walls(
                u - 0.114,
                u + 0.114,
                y - 0.114,
                y + 0.114,
                level,
                level + 0.843 * length,
                wood,
            )
            atlas.walls(
                x - length * 0.432,
                u,
                y - 0.094,
                y + 0.094,
                level + 1.94,
                level + 2.18,
                (224, 209, 185),
            )
            atlas.walls(
                x - length * 0.289,
                x - length * 0.059,
                y - beam * 0.636,
                y + beam * 0.636,
                level - 0.013,
                level + 1.1,
                (203, 179, 156),
            )
            atlas.walls(
                x - length * 0.296,
                x - length * 0.051,
                y - beam * 0.676,
                y + beam * 0.676,
                level + 0.59,
                level + 1.023,
                (60, 86, 94),
            )
    for k in range(round(w / 12.6)):
        x = w * (k + 0.58) / round(w / 12.6)
        atlas.walls(x - 0.069, x + 0.069, -8.664, -8.528, 0, 4.1, (53, 47, 38))
        atlas.walls(x - 0.23, x + 0.23, -8.82, -8.36, 4, 4.62, (214, 196, 171))
        atlas.walls(x - 0.32, x + 0.32, -8.91, -8.27, 4.61, 4.86, (53, 47, 38))
