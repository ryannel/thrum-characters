"""Casebound volumes. All cross-sections use the same finished size in metres."""

from math import cos, sin, asin, radians, sqrt
from .finish import patch, tile
from .gilding import bands, MARGIN, NX, NY


def spine_section(width, angle=120):
    """Circular back between the shoulders. The fore edge curves the other way."""
    half = width * 0.5
    a = radians(angle) * 0.5
    radius = half / sin(a)
    return radius, a, radius * (1 - cos(a))


def model(s, frame, w, d, h, n, quality=1, angle=120, binding=None):
    """Local X crosses signatures, Y runs to fore edge, Z from tail to head.

    quality -1 is tight shelf stock, 0 is window stock, 1 is exposed at arm's length and 2 is the study mesh.
    Each shares the circular section, physical boards, raised bands and curved paper.
    """
    if not (0.013 < w < 0.122 and 0.06 < d < 0.45 and 0.082 < h < 0.59):
        raise ValueError("Invalid book dimensions")
    n = n % (NX * NY)
    half = w / 2
    board = min(0.00305, w * 0.092)
    corner = min(0.0019, board * 0.67)
    page = half - board - 0.00028
    radius, a, sag = spine_section(w, angle)
    if quality == -1:
        return shelved(s, frame, w, d, h, n, angle, binding)
    material = "Bindings" if binding else "Spine"
    stations = binding["ribs"] if binding else bands(n)
    nx = (6, 12, 26)[quality]
    rib = min(0.00286, w * 0.053)
    # Material near the caps is pared down and then rolled over.
    edge = [(0, -0.00052), (0.00146, 0.00033), (0.0038, 0)]
    if quality == 2:
        edge = [
            (0, -0.00086),
            (0.00055, 0.00013),
            (0.0016, 0.00055),
            (0.00262, 0.00037),
            (0.0044, 0),
        ]
    if quality == 0:
        edge = [(0, 0)]
    heights = list(edge)
    detail = [
        (-1.3, 0),
        (-0.91, 0.236),
        (-0.61, 0.854),
        (0, 1),
        (0.61, 0.854),
        (0.91, 0.236),
        (1.3, 0),
    ]
    if quality == 1:
        detail = [(-1.23, 0), (-0.61, 0.897), (0.61, 0.897), (1.23, 0)]
    if quality == 0:
        detail = [(-1.37, 0), (0, 1), (1.37, 0)]
    for station in stations:
        half_band = min(0.00385, h * 0.0138)
        heights.extend(
            (h * station + offset * half_band, rib * t) for offset, t in detail
        )
    heights.extend((h - v, y) for v, y in reversed(edge))
    points = []
    tex = []
    faces = []
    shift = corner * 0.6
    # Grooves return into the front board at either shoulder. The raised band
    # diminishes against the groove, without exceeding the shelf pitch.
    shoulder = [
        (half, 0.0052, 0),
        (half, 0.00365, 0.006),
        (half - shift, 0.0023, 0.014),
        (half - 0.42 * shift, 0.0007, 0.023),
    ]
    if quality == 1:
        shoulder = [(half, 0.0052, 0), (half - shift, 0.0021, 0.014)]
    if quality == 0:
        shoulder = []
    curve = []
    for i in range(nx + 1):
        unit = i / nx
        theta = a * (2 * unit - 1)
        bend = max(0, 1 - abs(2 * unit - 1) ** 5)
        curve.append(
            (
                radius * sin(theta),
                radius * (cos(a) - cos(theta)),
                0.5 + radius * sin(theta) / w if binding else 0.036 + 0.928 * unit,
                theta,
                bend,
            )
        )
    contour = (
        [(-x, y, u, 0, 0) for x, y, u in shoulder]
        + curve
        + [(x, y, 1 - u, 0, 0) for x, y, u in reversed(shoulder)]
    )
    rows = len(heights)
    cols = len(contour)

    def stamp(u, t):
        if binding:
            left, right = binding["u"]
            return (left + u * (right - left), 0.004 + 0.992 * t)
        return (
            (n % NX + MARGIN + (1 - 2 * MARGIN) * u) / NX,
            1 - (n // NX + 1 - MARGIN - t * (1 - 2 * MARGIN)) / NY,
        )

    for i, (z, raised) in enumerate(heights):
        for j, (x, y, u, theta, bend) in enumerate(contour):
            dx = raised * sin(theta) * bend
            dy = -raised * cos(theta) * bend
            points.append(frame(x + dx, y + dy, z))
            tex.append(stamp(u, z / h))
            if i + 1 < rows and j + 1 < cols:
                k = i * cols + j
                faces.append((k, k + 1, k + cols + 1, k + cols))
    patch(s, material, points, tex, faces, True)

    def mesh(material, coords, faces, uv=None, smooth=False):
        patch(s, material, [frame(*v) for v in coords], uv, faces, smooth)

    # Overhanging boards. A thin leather joint, actual edges and a pastedown
    # face remain visible when the book lies flat, stands alone or leans.
    board_start = 0.0052 if quality else 0
    for side in (-1, 1):
        x0 = side * (half - board)
        x1 = side * half
        coords = [
            (x, y, z)
            for x in (x0, x1)
            for y, z in [(board_start, 0), (d, 0), (d, h), (board_start, h)]
        ]
        rim = [(j, (j + 1) % 4, (j + 1) % 4 + 4, j + 4) for j in range(4)]
        rim.append((3, 2, 1, 0))
        mesh("Calfskin", coords, rim if side > 0 else [t[::-1] for t in rim])
        uv = tile(n % 32, 8, 4, 0.008)
        outer = coords[4:] if side > 0 else [coords[i] for i in [5, 4, 7, 6]]
        mesh("Jackets" if side > 0 else "Backs", outer, [(0, 1, 2, 3)], uv)
        if quality:
            for yy, skin in (
                (board_start + 0.0019, 0.00032),
                (board_start + 0.0032, 0.00023),
            ):
                t = side * (half + 0.00008)
                u = yy / d if side > 0 else 1 - yy / d
                mesh(
                    material,
                    [
                        (t, yy - skin, 0),
                        (t, yy + skin, 0),
                        (t, yy + skin, h),
                        (t, yy - skin, h),
                    ],
                    [(0, 1, 2, 3) if side > 0 else (3, 2, 1, 0)],
                    [
                        stamp(u - 0.005, 0),
                        stamp(u + 0.005, 0),
                        stamp(u + 0.005, 1),
                        stamp(u - 0.005, 1),
                    ],
                )

    # A true concave fore edge, with the leaves set inside both boards.
    npaper = (4, 12, 52)[quality]

    def front(x):
        return radius * cos(a) - sqrt(max(0, radius * radius - x * x))

    p = []
    for j in range(npaper + 1):
        x = page * (2 * j / npaper - 1)
        y = front(x)
        p.append(
            (
                x,
                y + 0.00218,
                d - 0.0037 + y * 0.69 + (0.00034 * sin(j * 4.8 + n) if quality else 0),
            )
        )
    dz = min(0.0049, 0.0171 * h)
    coords = []
    text = []
    surfaces = []
    for j, (x, v0, v1) in enumerate(p):
        shift = 0.018 * (n % 13)
        t = shift + (x + half) / 0.148
        irregular = 0.00012 * (cos(j * 3.1 + n) + sin(j * 1.65)) if quality else 0
        coords.extend(
            [
                (x, v0, h - dz + irregular),
                (x, v1, h - dz + irregular),
                (x, v1, dz),
                (x, v0, dz),
            ]
        )
        text.extend(
            [(0, t), (d / 0.305, t), ((d + h) / 0.305, t), ((2 * d + h) / 0.305, t)]
        )
        if j == npaper:
            continue
        k = j * 4
        surfaces.extend([(k + q, k + q + 4, k + q + 5, k + q + 1) for q in range(3)])
    mesh("Deckle", coords, surfaces, text)
    for end, z in [(0, 0), (1, h)]:
        cap = []
        top = []
        for j, (x, y, u, theta, bend) in enumerate(curve):
            outer = points[len(shoulder) + j + end * (rows - 1) * cols]
            cap.extend(
                [
                    outer,
                    frame(x * 0.985, y + 0.00186, z + (-0.00058 if end else 0.00058)),
                ]
            )
            if j < nx:
                k = 2 * j
                face = (k, k + 2, k + 3, k + 1)
                top.append(face if end else face[::-1])
        patch(s, "Calfskin", cap, None, top, True)
        if quality:
            # Turn the leather in at each end. Return the lining all the way to
            # the paired boards instead of leaving a gap above the hinge groove.
            adj = -1 if end else 1
            inner = []
            for x, y, *_ in curve:
                inner.extend(
                    [
                        (x * 0.985, y + 0.00186, z + adj * 0.00058),
                        (x * 0.985, y + 0.00186, z + adj * dz * 1.5),
                    ]
                )
            mesh(
                "Calfskin",
                inner,
                [
                    (2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2)
                    if end
                    else (2 * i + 2, 2 * i + 3, 2 * i + 1, 2 * i)
                    for i in range(nx)
                ],
                smooth=True,
            )
            for sign in (-1, 1):
                # Bridge the shoulder between the board and endpaper.
                ring = [(half, edge[0][1] * -1)] + [
                    (x, y) for x, y, _ in reversed(shoulder)
                ]
                ring.extend(
                    [(half - board, board_start), (page, front(page) + 0.00186)]
                )
                ring.extend(
                    [
                        (x * 0.985, max(y + 0.00186, front(page) + 0.00186))
                        for x, y, *_ in curve[::-1]
                        if x * 0.985 > page
                    ]
                )
                verts = [
                    (sign * x, y, z + adj * dz0)
                    for dz0 in (0, dz * 1.2)
                    for x, y in ring
                ]
                count = len(ring)
                faces = [tuple(range(count))]
                faces.extend(
                    (j, j + count, (j + 1) % count + count, (j + 1) % count)
                    for j in range(count)
                )
                mesh(
                    "Calfskin",
                    verts,
                    faces if end == (sign == 1) else [t[::-1] for t in faces],
                )
        if quality:
            # Sewn headband nestled behind the rounded cap.
            for j in range(npaper):
                x0, y0, _ = p[j]
                x1, y1, _ = p[j + 1]
                adj = 1 if end else -1
                level = h - dz if end else dz
                height = level + adj * 0.00208
                coords = [
                    (x0, y0 - 0.00058, level),
                    (x1, y1 - 0.00058, level),
                    (x1, y1 + 0.0005, height),
                    (x0, y0 + 0.0005, height),
                    (x0, y0 + 0.0024, level),
                    (x1, y1 + 0.0024, level),
                ]
                mesh(
                    "Headband" if j % 3 else "InkGreen",
                    coords,
                    [(0, 1, 2, 3), (3, 2, 5, 4)],
                )
    return dict(
        width=w,
        depth=d,
        height=h,
        radius=radius,
        sag=sag,
        stations=list(stations),
        rib=rib,
        angle=angle,
    )


def shelved(s, frame, w, d, h, n, angle, binding):
    """Keep a convex silhouette and separate page block at a fraction of the close cost."""
    radius, a, sag = spine_section(w, angle)
    nseg = 6
    curve = [
        (radius * sin(t), radius * (cos(a) - cos(t)))
        for t in (a * (2 * i / nseg - 1) for i in range(nseg + 1))
    ]
    points = []
    tex = []
    for i, (x, y) in enumerate(curve):
        for end in (0, 1):
            points.append(frame(x, y, end * h))
            if binding:
                lo, hi = binding["u"]
                tex.append((lo + (hi - lo) * (x / w + 0.5), 0.004 + 0.992 * end))
            else:
                tex.append(
                    (
                        (n % NX + MARGIN + (1 - 2 * MARGIN) * i / nseg) / NX,
                        1 - (n // NX + 1 - MARGIN - end * (1 - 2 * MARGIN)) / NY,
                    )
                )
    patch(
        s,
        "Bindings" if binding else "Spine",
        points,
        tex,
        [(i, i + 2, i + 3, i + 1) for i in range(0, nseg * 2, 2)],
        True,
    )
    # The visible curved top and bottom are closed. The sides meet the spine shoulders.
    for end in (0, 1):
        z = h * end
        loop = [frame(x, y, z) for x, y in curve] + [
            frame(w / 2, d, z),
            frame(-w / 2, d, z),
        ]
        patch(
            s, "PageBlock", loop, None, [tuple(range(len(loop)))[:: 1 if end else -1]]
        )
    for sign in (-1, 1):
        x = sign * w / 2
        quad = [frame(x, y, z) for y, z in ((0, 0), (d, 0), (d, h), (0, h))]
        patch(s, "Calfskin", quad, None, [(0, 1, 2, 3) if sign > 0 else (3, 2, 1, 0)])
    patch(
        s,
        "PageBlock",
        [frame(x, d, z) for x, z in ((w / 2, 0), (-w / 2, 0), (-w / 2, h), (w / 2, h))],
        None,
    )
    return dict(angle=angle, sag=sag, radius=radius)


def standing(s, x, y, z, w, d, h, n, lean=0, quality=0, angle=120, binding=None):
    """Seat the lower corner on the shelf and rotate rigidly about the depth axis."""
    phi = asin(lean / h)
    c, t = cos(phi), sin(phi)

    def frame(i, j, k):
        return (
            x + max(0, -lean) + (i + w * 0.5) * c + k * t,
            y + j,
            z + w * 0.5 * abs(t) + k * c - i * t,
        )

    return model(s, frame, w, d, h, n, quality, angle, binding)


def lying(s, x, y, z, length, depth, height, yaw, n, quality=1):
    """Rotate the same volume so X becomes height and the spine faces forward."""
    c, t = cos(yaw), sin(yaw)

    def frame(i, j, k):
        a, b = length * 0.5 - k, j - depth * 0.5
        return (x + a * c - b * t, y + a * t + b * c, z + height * 0.5 + i)

    model(s, frame, height, depth, length, n, quality)
    return height + 0.00005
