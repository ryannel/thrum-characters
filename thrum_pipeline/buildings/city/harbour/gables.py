"""One dimensioned roof outline drives the cut elevation and the distant silhouette."""

from math import cos, sin, pi, hypot
from ...surfaces import MATERIALS


def profile(kind):
    """From the spring of one shoulder to the centre, as fractions of half-span and rise."""
    if kind == "steps":
        return [
            (1, 0),
            (1, 0.106),
            (0.837, 0.106),
            (0.837, 0.239),
            (0.688, 0.239),
            (0.688, 0.398),
            (0.553, 0.398),
            (0.553, 0.591),
            (0.46, 0.591),
            (0.46, 0.811),
            (0.263, 0.811),
            (0.263, 0.946),
            (0.119, 0.946),
            (0.119, 1),
            (0, 1),
        ]
    if kind == "peak":
        return [(1, 0), (1, 0.29), (0.81, 0.29), (0.81, 0.574), (0.61, 0.574), (0, 1)]
    if kind == "neck":
        return [
            (1, 0),
            (1, 0.076),
            (0.924, 0.076),
            (0.924, 0.115),
            (0.81, 0.122),
            (0.72, 0.169),
            (0.648, 0.236),
            (0.60, 0.33),
            (0.565, 0.424),
            (0.553, 0.511),
            (0.553, 0.80),
            (0.498, 0.82),
            (0.498, 0.902),
            (0.396, 0.937),
            (0.23, 0.949),
            (0.176, 0.986),
            (0, 1),
        ]
    if kind == "pediment":
        return [
            (1, 0),
            (1, 0.068),
            (0.832, 0.068),
            (0.832, 0.213),
            (0.79, 0.247),
            (0.755, 0.272),
            (0.704, 0.383),
            (0.675, 0.694),
            (0.627, 0.706),
            (0.627, 0.812),
            (0, 1),
        ]
    if kind == "bell":
        path = [(1, 0), (1, 0.083), (0.913, 0.083)]
        for t in (j / 18 for j in range(1, 19)):
            # An ogee from the lower volute to the stem.
            path.append(
                (0.913 - 0.416 * (1 - (1 - t) ** 3), 0.083 + 0.739 * (t * t * (2 - t)))
            )
        return (
            path
            + [(0.453, 0.822)]
            + [
                (0.453 * cos(j * pi / 18), 0.822 + 0.178 * sin(j * pi / 18))
                for j in range(1, 10)
            ]
        )
    raise ValueError(f"Unsupported gable {kind}")


def outline(p):
    """Left to right. Cornices and the margins beside asymmetric gables remain flat."""
    e = p.height
    cap = p.lot.get("gable")
    path = [(0.003, e)]
    if cap:
        x, b, h = cap["center"], cap["span"] * 0.5, cap["apex"] - e
        q = profile(p.lot["crown"])
        path.extend((x - b * u, e + v * h) for u, v in q)
        path.extend((x + b * u, e + v * h) for u, v in reversed(q[:-1]))
    path.append((p.w - 0.003, e))
    return path


def cornice(s, a, b, z, large=False):
    if b - a < 0.08:
        return
    for rise, depth, thick, mat in [
        (-0.164, 0.089, 0.056, "Limestone"),
        (-0.101, 0.132, 0.066, "Ivory"),
        (-0.042, 0.171, 0.061, "Limestone"),
        (0.019, 0.213, 0.069, "Ivory"),
        (0.059, 0.214, 0.018, "Lead"),
    ]:
        s.box(mat, (a + b) * 0.5, -depth * 0.5, z + rise, b - a, depth + 0.019, thick)
    if large:
        count = max(1, round((b - a) / 0.277))
        for k in range(count):
            x = a + (b - a) * (k + 0.5) / count
            s.box("Ivory", x, -0.092, z - 0.209, 0.116, 0.174, 0.159)
            s.box("Limestone", x, -0.065, z - 0.288, 0.087, 0.11, 0.055)


def curl(s, x, z, r, side, material="Ivory", y=-0.12):
    last = None
    for i in range(25):
        a = i * pi / 15
        w = r * (1 - 0.79 * i / 24)
        q = (x - side * sin(a) * w, y, z - cos(a) * w)
        if last:
            s.rod(material, last, q, r * (0.168 - 0.062 * i / 24), 7)
        last = q
    s.oval(material, *last, r * 0.172, r * 0.161, r * 0.16, 7)


def finial(s, x, z, r=0.137):
    s.turned(
        "Limestone",
        x,
        0.075,
        [
            (z, r * 0.9),
            (z + 0.083, r),
            (z + 0.109, r * 0.72),
            (z + 0.18, r * 0.44),
            (z + 0.202, r * 0.8),
        ],
        10,
    )
    s.oval("Ivory", x, 0.075, z + 0.186 + r, r, r, r * 1.14, 10)
    s.rod(
        "Zinc", (x, 0.075, z + 0.181 + r * 2), (x, 0.075, z + 0.269 + r * 2), 0.024, 7
    )


def ornament(s):
    p = s.plan
    s.level = "Roof"
    s.select("Carving")
    e = p.height
    cap = p.lot["gable"]
    if not cap:
        cornice(s, 0.006, p.w - 0.006, e, True)
        return
    x, b, top = cap["center"], cap["span"] * 0.5, cap["apex"]
    kind = p.lot["crown"]
    path = outline(p)
    high = top - e
    steps = kind in ("peak", "steps")
    # Keep the same outline on both faces. Projecting courses follow the stonework.
    for i, (a, c) in enumerate(zip(path, path[1:])):
        if abs(a[1] - c[1]) < 0.001:
            if abs(a[0] - c[0]) < 0.024:
                continue
            if steps and min(a[1], c[1]) < top - 0.031:
                s.box(
                    "Limestone",
                    (a[0] + c[0]) / 2,
                    0.071,
                    a[1] + 0.011,
                    c[0] - a[0] + 0.098,
                    0.494,
                    0.071,
                )
                s.box(
                    "Ivory",
                    (a[0] + c[0]) / 2,
                    0.084,
                    a[1] + 0.071,
                    c[0] - a[0] + 0.132,
                    0.523,
                    0.056,
                )
            elif i in (0, len(path) - 2):
                cornice(s, a[0], c[0], e)
        if steps and abs(a[0] - c[0]) < 0.001:
            continue
        if not steps:
            s.bar("Limestone", a, c, -0.025, 0.165, 0.21)
            s.bar(
                "Ivory",
                (a[0], a[1] + 0.026),
                (c[0], c[1] + 0.026),
                -0.149,
                0.073,
                0.064,
            )
        s.bar("Lead", (a[0], a[1] + 0.066), (c[0], c[1] + 0.066), 0.111, 0.05, 0.422)
    if kind == "steps":
        for sign in (-1, 1):
            finial(s, x + sign * 0.354 * b, e + 0.81 * high, 0.095)
        # Weather vane above the centre block.
        s.rod("Iron", (x, 0.04, top), (x, 0.04, top + 0.849), 0.024, 8)
        s.rod(
            "Gold",
            (x - 0.473, 0.04, top + 0.533),
            (x + 0.473, 0.04, top + 0.533),
            0.018,
            6,
        )
        s.prism(
            "Gold",
            [
                (x + 0.53, top + 0.536),
                (x + 0.336, top + 0.431),
                (x + 0.336, top + 0.639),
            ],
            0.016,
            0.057,
        )
        s.oval("Gold", x, 0.04, top + 0.828, 0.075, 0.075, 0.081)
        for side in (-1, 1):
            curl(s, x + side * 0.176, top + 0.329, 0.152, side, "Iron", 0.055)
    elif kind == "peak":
        finial(s, x, top + 0.031, 0.1)
    else:
        for sign in (-1, 1):
            u = x + sign * (b * 0.846)
            if b > 1.8:
                finial(s, x + sign * 0.93 * b, e + 0.115 * high, 0.112)
            curl(s, u, e + 0.118 * high + 0.041, min(0.224, b * 0.135), sign)
        if kind == "pediment":
            cornice(s, x - 0.686 * b, x + 0.686 * b, e + 0.803 * high)
            s.prism(
                "Limestone",
                [
                    (x - 0.51 * b, e + 0.826 * high),
                    (x + 0.51 * b, e + 0.826 * high),
                    (x, top - 0.12),
                ],
                -0.084,
                0.019,
            )
        if kind == "neck":
            cornice(s, x - 0.57 * b, x + 0.57 * b, e + 0.844 * high)
            for sign in (-1, 1):
                curl(s, x + sign * 0.268 * b, e + 0.916 * high, 0.142, sign)
        if kind == "bell":
            for j in range(-2, 3):
                a = j * 0.34
                z = top - 0.232 - abs(j) * 0.048
                s.rod(
                    "Ivory",
                    (x + 0.263 * sin(a), -0.128, z),
                    (x + 0.456 * sin(a), -0.139, z + 0.149 * cos(a)),
                    0.044,
                    6,
                )
    # A functional-looking lifting beam, plus its bracket and hook, deliberately
    # above the measured sash. Its position changes with the crown height.
    if high > 2.8:
        lintel = max(
            (p.lot["attic"][1] + p.lot["attic"][3]) if p.lot["attic"] else e, top - 1.42
        )
        z = min(top - 0.537, lintel + 0.399)
        s.select("Hoist", 0.003)
        s.box("Oak", x, -0.484, z, 0.154, 1.51, 0.164)
        s.box("Iron", x, -1.194, z, 0.171, 0.097, 0.192)
        s.rod("Iron", (x, 0.005, z - 0.27), (x, -0.65, z - 0.032), 0.029, 7)
        s.rod("Iron", (x, -1.103, z - 0.088), (x, -1.103, z - 0.203), 0.016, 6)
        s.band(
            "Iron", x, z - 0.241, 0.042, 0.063, 0.89, 2 * pi + 0.19, -1.117, -1.09, 14
        )
    if high > 4.18:
        if p.lot["attic"]:
            base = p.lot["attic"][1] + p.lot["attic"][3]
        else:
            base = e
        if z - base > 1.17:
            t = base + (z - base) * 0.495
            s.select("Oculus")
            s.band("Ivory", x, t, 0.236, 0.34, 0, 2 * pi, -0.126, 0.025, 28)
            s.prism(
                "Ink",
                [
                    (x + 0.24 * cos(j * pi / 13), t + 0.24 * sin(j * pi / 13))
                    for j in range(26)
                ],
                -0.026,
                0.017,
            )
            for i in range(-2, 3):
                s.box("Lead", x, -0.064, t + i * 0.075, 0.326, 0.047, 0.034)


def pitched(s):
    p = s.plan
    e, w, d = p.height, p.w, p.depth
    z = e + p.rise
    s.level = "Roof"
    s.select("GableWall")
    points = [(0.005, e - 0.027), (w - 0.005, e - 0.027), (w * 0.5, z)]
    s.prism(p.wall, points, d - 0.221, d - 0.008)
    # Recede the ridge to the rear of the attic return. The tiled hip closes
    # the visible shoulders on a stepped or curved crown without blocking glass.
    low = e + 0.033
    nose = 1.23 if p.lot["attic"] else 0.336
    peak = min(d * 0.481, nose + w * 0.44)
    front = (w * 0.5, peak, z + 0.091)
    back = (w * 0.5, d + 0.104, z + 0.091)
    left, right = (0.018, nose, low), (w - 0.018, nose, low)
    s.box(
        "Lead", w * 0.5, nose * 0.5 + 0.127, e - 0.049, w - 0.025, nose - 0.207, 0.112
    )
    MATERIALS["Pantiles"] = ("ffffff", 0.72, 0, None)
    s.select("Clay")
    s.mesh(
        "Pantiles",
        [
            left,
            right,
            front,
            back,
            (0.018, d + 0.104, low),
            (w - 0.018, d + 0.104, low),
        ],
        [(0, 1, 2), (0, 2, 3, 4), (1, 5, 3, 2)],
    )
    s.select("Ridge")
    for a, b in [(left, front), (right, front), (front, back)]:
        s.rod("Russet", a, b, 0.092, 10)
    for x in (0.07, w - 0.07):
        s.rod("Zinc", (x, 0.22, e + 0.055), (x, d - 0.014, e + 0.055), 0.084, 8)
    s.select("Stack")
    x = w * 0.5 + min(1, w * 0.168) * (-1 if p.index % 2 else 1)
    y = d * (0.49 + 0.107 * (p.index % 3))
    h = z + 0.532
    s.block(p.wall, x - 0.34, x + 0.34, y - 0.32, y + 0.32, z - 2.27, h)
    for z1, wide, mat in (
        (h - 0.317, 0.716, "Limestone"),
        (h - 0.076, 0.748, "Lead"),
        (h, 0.843, "Ivory"),
    ):
        s.box(mat, x, y, z1, wide, wide, 0.101)
    for k in (-1, 1):
        cx = x + k * 0.181
        s.turned(
            "Terracotta",
            cx,
            y,
            [
                (h + 0.036, 0.132),
                (h + 0.4, 0.115),
                (h + 0.468, 0.143),
                (h + 0.499, 0.145),
            ],
            10,
        )
        s.rod("Shadow", (cx, y, h + 0.5), (cx, y, h + 0.507), 0.109, 8)


def unwrap(p, face, x, y, z):
    if abs(face.normal.y) > 0.15:
        nose = 1.23 if p.lot["attic"] else 0.336
        return x / 2.1, hypot(y - nose, z - p.height) / 2.75
    return y / 2.1, hypot(min(x, p.w - x), z - p.height) / 2.75
