"""Optional market dressing for a grid of six-shop rows. No image input required."""

from random import Random

# Every street owner is assigned one unique family name within this grid.
OWNERS = (
    "ALDER BELL CARTER DOVE ELLIS FOX GREEN HALL IVES JACKSON KING LEIGH "
    "MILLER NORTH OAKES PAGE QUINN REED SHAW TATE VALE WELLS YOUNG YORK"
).split()
SUFFIXES = {
    "Produce": ("GREENGROCERS", "FARM SHOP", "FRUIT & VEG"),
    "Tea": ("TEA ROOM", "COFFEE", "TEAS"),
    "General": ("BARBERS", "STORES", "HABERDASHERY", "SUNDRIES"),
    "Bakery": ("BAKERY", "BREAD", "CAKES"),
    "Books": ("BOOKS", "PRINTS", "BOOKSELLERS"),
    "Draper": ("TEXTILES", "TAILORS", "LINENS"),
}


def curate(layout, palette, sequence, seed):
    if not 0 <= sequence < len(OWNERS):
        raise ValueError("This name set supports up to 24 different rows")
    rand = Random(f"market.{seed}.{sequence}")
    for i, art in enumerate(palette["lots"]):
        if i == 0:
            art["left_corner"] = True
        kind = art["shop"]
        owner = OWNERS[
            (sequence * 5 + list(SUFFIXES).index(kind) * 7 + seed) % len(OWNERS)
        ]
        trade = rand.choice(SUFFIXES[kind])
        art["label"] = owner + "  " + trade
        if trade == "BARBERS":
            items = ["barber"]
        elif kind == "Produce":
            items = ["boxes", rand.choice(("awning", "sign"))]
        elif kind == "Tea":
            items = ["board", rand.choice(("awning", "sign"))]
        elif kind == "Books":
            items = rand.choice(([], ["sign"]))
        elif kind == "Bakery":
            items = rand.choice((["awning"], ["awning", "board"], ["board"]))
        else:
            items = rand.choice(([], ["shutter"], ["sign"], [], ["board"]))
        art["extras"] = items
    layout["public_space"] = {"market_seed": (seed * 31 + sequence) % 100000}


def landscape(key, length):
    """Lot offsets never control street furniture. Keep the lamp and walking zones clear."""
    if key is None:
        return []
    if (
        not isinstance(key, dict)
        or set(key) != {"market_seed"}
        or type(key["market_seed"]) is not int
    ):
        raise ValueError("Street dressing expects a market_seed integer")
    if not 14 <= length <= 72:
        raise ValueError("Market streets need 14 to 72 m of pavement")
    seed = key["market_seed"]
    rng = Random(seed + 836)
    n = max(1, round(length / 14))
    if abs(length - 42) <= 0.0021:
        locations = [13.74, 28.07]
    elif n == 1:
        locations = [length * 0.21]
    else:
        locations = [j * length / n for j in range(1, n)]
    if seed % 3 == 2 and len(locations) > 1:
        locations.pop(rng.randrange(len(locations)))
    return [
        (
            seed * 2 + i,
            round(x + rng.uniform(-1.1, 1.1), 3),
            -2.64,
            round(rng.uniform(5.83, 6.83), 3),
        )
        for i, x in enumerate(locations)
    ]


def stations(seed, length):
    """Allocate disjoint intervals to kerb furniture, leaving the footway clear."""
    n = round(length / 14)
    used = [((k + 0.5) * length / n, 0.34) for k in range(n)]
    used.extend((x, 0.75) for _, x, _, _ in landscape({"market_seed": seed}, length))

    def place(prefer, width):
        options = [prefer, *[j * 0.05 for j in range(round(20 * length))]]
        candidates = [
            x
            for x in options
            if width + 0.32 <= x <= length - 0.32 - width
            and all(abs(x - u) > r + width + 0.15 for u, r in used)
        ]
        if not candidates:
            raise ValueError("Pavement is too short to fit all street furniture")
        at = min(candidates, key=lambda x: abs(prefer - x))
        used.append((at, width))
        return round(at, 3)

    bench = place(3.713 if seed % 2 else length - 3.446, 0.88)
    stand = place(11.15 if seed % 2 else length - 9.36, 0.91)
    post = place(16.615 if seed % 3 else length - 10.737, 0.33)
    return bench, stand, post


def bench(s, x):
    s.select("Bench", 0.004)
    for k in (-1, 1):
        for m in (-1, 1):
            s.rod(
                "Iron",
                (x + k * 0.628, -2.62 + m * 0.202, 0.009),
                (x + k * 0.628, -2.62 + m * 0.186, 0.423),
                0.043,
                8,
            )
        s.box("Iron", x + k * 0.628, -2.62, 0.415, 0.066, 0.542, 0.066)
        s.rod(
            "Iron",
            (x + k * 0.628, -2.83, 0.38),
            (x + k * 0.628, -2.961, 0.947),
            0.038,
            8,
        )
    for j in range(5):
        s.box("Oak", x, -2.839 + 0.109 * j, 0.466, 1.712, 0.092, 0.057)
    for j in range(3):
        s.box("Oak", x, -2.821 - 0.027 * j, 0.625 + 0.127 * j, 1.712, 0.061, 0.106)


def fit(s, key, length):
    from .canopy import crown
    from ..surfaces import MATERIALS

    MATERIALS["Plant.Leaves"] = ("ffffff", 0.86, 0, None)
    MATERIALS["Plant.Bark"] = ("645143", 0.89, 0, "wood")
    canopies = []
    for i, (seed, x, y, height) in enumerate(landscape(key, length)):
        canopies.append(crown(s, seed, x, y, height, i + 1))
        s.select("TreePits")
        s.box("Ink", x, y, 0.011, 1.33, 0.922, 0.018)
        for direction in (-1, 1):
            s.box("Iron", x, y + direction * 0.449, 0.020, 1.391, 0.065, 0.037)
            s.box("Iron", x + direction * 0.676, y, 0.020, 0.073, 0.959, 0.037)
        for j in range(-9, 10):
            if abs(j) >= 4:
                s.box("Iron", x + 0.069 * j, y, 0.029, 0.03, 0.881, 0.019)
    seat, _, a = stations(key["market_seed"], length)
    bench(s, seat)
    s.select("Postbox")
    y = -2.758
    if key["market_seed"] % 2:
        s.turned(
            "Iron", a, y, [(0, 0.283), (0.13, 0.272), (0.164, 0.251), (0.304, 0.25)], 12
        )
        s.turned(
            "Claret",
            a,
            y,
            [
                (0.301, 0.251),
                (1.128, 0.251),
                (1.189, 0.323),
                (1.241, 0.323),
                (1.316, 0.177),
                (1.336, 0.039),
            ],
            16,
        )
        s.box("Brass", a, y + 0.236, 0.991, 0.29, 0.036, 0.089)
        s.box("Ink", a, y + 0.26, 0.991, 0.251, 0.021, 0.057)
        s.box("Ivory", a, y + 0.254, 0.701, 0.172, 0.03, 0.236)
    else:
        s.turned(
            "Marine",
            a,
            y,
            [(0, 0.221), (0.12, 0.253), (0.79, 0.268), (0.854, 0.324), (0.891, 0.324)],
            16,
        )
        s.turned("Ink", a, y, [(0.882, 0.313), (0.93, 0.212)], 16)

    return canopies


def coarse(atlas, key, length):
    """Retain the foliage outline and kerb markings in the single atlas draw."""
    for v in (0.412, 0.588):
        y = -3.3 - v
        atlas.face(
            [
                (0, y - 0.045, -0.121),
                (length, y - 0.045, -0.121),
                (length, y + 0.045, -0.121),
                (0, y + 0.045, -0.121),
            ],
            (179, 151, 73),
        )
    tree_proxies(atlas, landscape(key, length))


def tree_proxies(atlas, trees):
    from math import tau, cos, sin
    from .canopy import prune

    leaf = atlas.leaf_swatches()
    for seed, x, y, height in trees:
        atlas.walls(
            x - 0.129, x + 0.129, y - 0.129, y + 0.129, 0, height * 0.68, (96, 69, 55)
        )
        accent = Random(seed + 196)
        for j in range(23):
            phi = j * 2.39996
            z = height * (0.559 + 0.0158 * j)
            r = height * 0.215 * (1 - 0.53 * (j / 22) ** 2) * accent.uniform(0.82, 1.12)
            cx, cy = x + cos(phi) * r, y + sin(phi) * r
            radius = height * accent.uniform(0.101, 0.143)
            base = prune((cx, cy, z - radius * 0.95), y)
            top = prune((cx, cy, z + radius * 1.04), y)
            ring = []
            for k in range(7):
                a = tau * k / 7 + phi
                dx = radius * accent.uniform(0.79, 1.285)
                ring.append(
                    prune(
                        (
                            cx + dx * cos(a),
                            cy + dx * sin(a),
                            z + accent.uniform(-0.255, 0.256),
                        ),
                        y,
                    )
                )
            for k, pt in enumerate(ring):
                atlas.face([base, pt, ring[k - 1]], uv=leaf[(k + j) % 2])
                atlas.face([ring[k - 1], pt, top], uv=leaf[(k + j) % 2 + 1])
        # Low branches on the trunk keep it rooted at shallow viewing angles.
        for sign in (-1, 1):
            a = (x, y - 0.068, height * 0.36)
            b = (x + sign * height * 0.141, y, height * 0.632)
            atlas.face(
                [
                    a,
                    (b[0] + 0.101, y, b[2]),
                    (b[0] - 0.101, y, b[2]),
                    (x - 0.101, y - 0.068, a[2]),
                ],
                (96, 69, 55),
            )
