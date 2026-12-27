"""Small public gardens on the free ground in the middle of a four-sided block."""

from math import cos, sin, pi, tau
from pathlib import Path
from random import Random
from .geometry import Lot, install_palette
from .plan import Plan
from .crossing import Ground, SIDE
from .canopy import crown, finish
from .compile import code_digest, fingerprint
from .neighbourhood import bench
from .streetscape import lamp
from ..runtime import restore_tangents
from ..surfaces import MATERIALS, generate
from .cell import batch
from .package import stats
from ...receipts import atomic_write_json, sha256_file
from ...verify.glb_audit import parse_glb_chunks
from .addresses import read

C = SIDE / 2
TYPES = ("Fountain", "Pavilion", "Glasshouse")


def ring(count, r, z):
    return [
        (C + r * cos((j + 0.5) * tau / count), -C + r * sin((j + 0.5) * tau / count), z)
        for j in range(count)
    ]


def fountain(s):
    s.select("Stonework", 0.01)
    s.turned(
        "Limestone",
        C,
        -C,
        [
            (0.01, 1.96),
            (0.126, 1.96),
            (0.2, 1.846),
            (0.556, 1.846),
            (0.577, 1.903),
            (0.67, 1.902),
        ],
        36,
    )
    s.turned("Pool", C, -C, [(0.665, 1.718), (0.678, 1.718)], 36)
    s.turned(
        "Bath",
        C,
        -C,
        [
            (0.67, 0.565),
            (0.748, 0.565),
            (0.779, 0.491),
            (1.05, 0.24),
            (1.13, 0.261),
            (1.18, 0.335),
            (1.223, 0.329),
            (1.56, 0.228),
            (1.745, 0.742),
            (1.87, 0.886),
            (1.932, 0.888),
        ],
        24,
    )
    s.turned("Pool", C, -C, [(1.928, 0.81), (1.944, 0.81)], 24)
    s.turned(
        "Limestone",
        C,
        -C,
        [(1.94, 0.18), (2.08, 0.177), (2.11, 0.196), (2.206, 0.119)],
        16,
    )
    s.oval("Brass", C, -C, 2.31, 0.153, 0.153, 0.175)
    for i in range(10):
        a, b = cos(i * tau / 10), sin(i * tau / 10)

        def jet(t):
            r = 0.809 + 0.548 * t
            return C + a * r, -C + b * r, 1.956 + 0.42 * t - 1.715 * t * t

        s.select("Jets")
        for step in range(9):
            s.rod("Foam", jet(step / 9), jet((step + 1) / 9), 0.025 - step * 0.0012, 6)
        _, _, h = jet(1)
        s.oval("Foam", C + a * 1.35, -C + b * 1.35, h + 0.033, 0.09, 0.13, 0.048, 7)


def pavilion(s):
    s.select("Steps", 0.012)
    s.turned(
        "Limestone",
        C,
        -C,
        [
            (0.01, 3.54),
            (0.158, 3.54),
            (0.161, 3.26),
            (0.321, 3.26),
            (0.324, 2.98),
            (0.491, 2.98),
        ],
        8,
    )
    s.turned("Oak", C, -C, [(0.49, 2.831), (0.548, 2.831)], 8)
    s.select("Iron")
    corners = ring(8, 2.56, 0.545)
    for k, (x, y, z) in enumerate(corners):
        s.turned(
            "Pine",
            x,
            y,
            [
                (z, 0.143),
                (0.777, 0.143),
                (0.82, 0.09),
                (1.497, 0.082),
                (1.532, 0.117),
                (1.621, 0.104),
                (1.67, 0.07),
                (3.274, 0.064),
                (3.36, 0.108),
                (3.44, 0.151),
                (3.61, 0.151),
            ],
            10,
        )
        s.turned("Gold", x, y, [(3.268, 0.091), (3.328, 0.102)], 10)
        u, v, _ = corners[k - 1]
        for x0, y0, x1, y1 in [(x, y, u, v), (u, v, x, y)]:
            s.rod(
                "Pine",
                (x0, y0, 2.878),
                (x0 + (x1 - x0) * 0.341, y0 + (y1 - y0) * 0.341, 3.57),
                0.048,
                6,
            )
        if k not in (2, 6):
            for h in (0.732, 1.544):
                s.rod("Pine", (x, y, h), (u, v, h), 0.055, 8)
            for i in range(1, 11):
                a, b = x + (u - x) * i / 11, y + (v - y) * i / 11
                s.rod("Iron", (a, b, 0.732), (a, b, 1.544), 0.018, 6)
                if i % 2 == 0:
                    s.oval("Gold", a, b, 1.193, 0.054, 0.054, 0.069, 6)
    s.select("Roof")
    s.turned("Pine", C, -C, [(3.52, 2.96), (3.71, 3.085)], 8)
    s.turned("Ivory", C, -C, [(3.71, 3.085), (3.822, 3.08)], 8)
    s.turned(
        "Copper",
        C,
        -C,
        [(3.806, 3.234), (3.879, 3.237), (4.48, 1.34), (5.19, 0.171)],
        8,
    )
    for t in range(8):
        v = (C + 3.238 * cos(t * pi / 4), -C + 3.238 * sin(t * pi / 4), 3.881)
        mid = (C + (v[0] - C) * 1.34 / 3.238, -C + (v[1] + C) * 1.34 / 3.238, 4.496)
        s.rod("Pine", v, mid, 0.034, 6)
        s.rod("Pine", mid, (C, -C, 5.305), 0.034, 6)
    s.turned("Pine", C, -C, [(5.16, 0.172), (5.38, 0.171), (5.75, 0.05)], 12)
    s.oval("Gold", C, -C, 5.834, 0.114, 0.114, 0.15, 9)


def perennial(s, x, y, z, height, seed):
    rng = Random(seed)
    s.rod("Plants", (x, y, z), (x, y, z + height), height * 0.016, 5)
    for k in range(17):
        angle = k * 2.39996 + rng.uniform(-0.24, 0.24)
        a, b = cos(angle), sin(angle)
        level = k / 20
        center = z + level * height
        radius = height * (0.476 - 0.242 * level) * rng.uniform(0.74, 1.03)
        width = radius * 0.267

        def at(d, u, v):
            return x + a * d - b * u, y + b * d + a * u, center + v

        points = [
            at(0, 0, 0),
            at(radius * 0.51, -width, 0.174 * height),
            at(radius, 0, 0.129 * height),
            at(radius * 0.51, width, 0.174 * height),
            at(radius * 0.51, 0, 0.226 * height),
        ]
        s.mesh(
            ("Plants", "Leaf", "Lawn")[k % 3],
            points,
            [(n, (n + 1) % 4, 4) for n in range(4)],
        )
        if k % 3 == 0:
            s.oval(
                ("Red", "Ochre", "Paper")[seed % 3],
                *at(radius * 0.535, 0, 0.254 * height),
                width * 0.71,
                width * 0.74,
                width * 0.93,
                6,
            )


def glasshouse(s):
    s.select("Beds")
    for x in (-1.71, 1.71):
        s.box("Brick", C + x, -C, 0.378, 1.02, 6.6, 0.698)
        for j in range(9):
            y = -C - 2.893 + j * 0.726
            s.turned(
                "Terracotta",
                C + x,
                y,
                [(0.716, 0.226), (1.121, 0.32), (1.168, 0.345)],
                8,
            )
            perennial(s, C + x, y, 1.14, 0.86 + (0.141 * (j % 3)), int(100 * x) + j)
    s.select("ColdFrame")
    for k in (-1, 1):
        x = C + k * 2.35
        s.box("Brick", x, -C, 0.332, 0.163, 7.23, 0.636)
        s.box("Ivory", x, -C, 0.649, 0.199, 7.39, 0.103)
        for h in (1.832, 2.716):
            s.box("Pine", x, -C, h, 0.116, 7.3, 0.114)
        for j in range(9):
            y = -C - 3.6 + j * 0.90
            s.box("Pine", x, y, 1.677, 0.106, 0.096, 2.114)
            s.rod("Pine", (x, y, 2.723), (C, y, 3.787), 0.062, 8)
        s.mesh(
            "Glazing",
            [
                (x, -C - 3.6, 0.639),
                (x, -C + 3.6, 0.639),
                (x, -C + 3.6, 2.7),
                (x, -C - 3.6, 2.7),
            ],
            [(0, 1, 2, 3) if k > 0 else (3, 2, 1, 0)],
        )
        s.mesh(
            "Glazing",
            [
                (x, -C - 3.6, 2.7),
                (x, -C + 3.6, 2.7),
                (C, -C + 3.6, 3.766),
                (C, -C - 3.6, 3.766),
            ],
            [(0, 1, 2, 3) if k > 0 else (3, 2, 1, 0)],
        )
        y = -C + 3.60 * k
        for sign in (-1, 1):
            s.box("Brick", C + sign * 1.5, y, 0.332, 1.7, 0.14, 0.636)
            s.box("Pine", C + sign * 0.661, y, 1.251, 0.11, 0.14, 2.46)
            s.box("Pine", C + sign * 1.52, y, 1.815, 0.075, 0.097, 2.291)
            a = C + sign * 0.66
            s.mesh(
                "Glazing",
                [
                    (a, y, 0.623),
                    (C + sign * 2.35, y, 0.623),
                    (C + sign * 2.35, y, 2.718),
                    (a, y, 3.451),
                ],
                [(3, 2, 1, 0) if k * sign > 0 else (0, 1, 2, 3)],
            )
        s.box("Ivory", C, y, 2.45, 4.85, 0.154, 0.166)
        s.box("Pine", C, y, 3, 0.076, 0.137, 1.52)
    s.box("Pine", C, -C, 3.77, 0.16, 7.77, 0.177)
    for k in range(-9, 10):
        s.oval("Pine", C, -C + 0.4 * k, 3.935, 0.077, 0.077, 0.147, 6)


def trees(kind):
    rng = Random("gardens" + kind)
    for i, (dx, dy) in enumerate([(-1, 1), (1, 1), (1, -1), (-1, -1)]):
        yield (
            C + dx * rng.uniform(5.55, 7.5),
            -C + dy * rng.uniform(5.55, 7.5),
            rng.uniform(6.7, 9.3),
            328 + i * 21 + TYPES.index(kind),
        )


def park(kind):
    s = Lot(Plan(dict(id=kind), 0, "public"))
    s.level = "Green"
    s.select("Floor")
    s.box("Paving", C, -C, -0.134, SIDE, SIDE, 0.21)
    s.select("Centre", 0.004)
    s.turned("Limestone", C, -C, [(-0.051, 4.77), (0.005, 4.77)], 32)
    for i in range(4):
        angle = i * pi / 2
        a, b = cos(angle), sin(angle)
        with s.along((C, -C), (C + a, -C + b)):
            s.select("Kerb", 0.008)
            s.box("Lawn", 6.47, 6.47, 0.049, 8.64, 8.64, 0.154)
            for k in (2.12, 10.8):
                s.box("Limestone", 6.46, k, 0.076, 8.76, 0.141, 0.184)
                s.box("Limestone", k, 6.46, 0.076, 0.141, 8.76, 0.184)
            s.select("Paths", 0.003)
            for j in range(7):
                for n in range(5):
                    s.box(
                        "Mortar" if not n % 4 else "Limestone",
                        4.95 + j * 0.884,
                        (n - 2) * 0.718,
                        -0.023,
                        0.872,
                        0.71,
                        0.072,
                    )
            lamp(s, 9.37, 1.678)
            with s.along((0, 0.963), (1, 0.963)):
                bench(s, 7.1)
            s.select("Borders")
            for j in range(12):
                x = 3.726 + j * 0.535
                s.oval("Plants", x, 2.77, 0.326, 0.349, 0.26, 0.26, 7)
                perennial(s, x, 2.583, 0.156, 0.54 + 0.101 * ((i + j) % 3), 15 * i + j)
    dict(Fountain=fountain, Pavilion=pavilion, Glasshouse=glasshouse)[kind](s)
    canopies = [
        crown(s, seed, x, y, h, i) for i, (x, y, h, seed) in enumerate(trees(kind))
    ]
    return s, canopies


def cheap(folder, kind):
    a = Ground()
    a.box(0, 0, SIDE, SIDE, -0.24, -0.029, (170, 158, 138))
    for x in (-10.8, 2.12):
        for z in (-10.8, 2.12):
            a.box(
                C + x, C + z, C + x + 8.68, C + z + 8.68, -0.042, 0.157, (110, 137, 72)
            )
    for x, y, h, seed in trees(kind):
        a.disc(x, -y, 0.194, 0.13, h * 0.736, (79, 59, 46), 7)
        for j in range(7):
            phi = j * 2.39996
            cx = x + (1.21 - 0.071 * j) * cos(phi)
            cz = -y + (1.21 - 0.071 * j) * sin(phi)
            base = h * (0.425 + 0.055 * j)
            low = (cx, -cz, base)
            high = (cx, -cz, base + h * 0.319)
            mid = [
                (
                    cx + 1.24 * cos(tau * k / 6),
                    -cz + 1.25 * sin(tau * k / 6),
                    base + h * 0.143,
                )
                for k in range(6)
            ]
            for k, p in enumerate(mid):
                a.face([p, mid[k - 1], low], (60, 82, 39))
                a.face([mid[k - 1], p, high], (105, 139, 47))
    if kind == "Fountain":
        a.disc(C, C, 1.95, 0.0, 0.58, (177, 162, 143), 12)
        a.disc(C, C, 0.61, 0.58, 2.1, (168, 141, 103), 8)
    elif kind == "Pavilion":
        a.disc(C, C, 3.4, 0.0, 0.53, (165, 155, 122), 8)
        for x, y, _ in ring(8, 2.56, 0.546):
            a.disc(x, -y, 0.103, 0.524, 3.53, (48, 68, 46), 5)
        a.disc(C, C, 3.285, 3.51, 3.89, (71, 92, 76), 8)
        r = ring(8, 3.27, 3.89)
        for i, p in enumerate(r):
            a.face([r[i - 1], p, (C, -C, 5.48)], (54, 116, 95))
    else:
        a.box(C - 2.37, C - 3.66, C + 2.37, C + 3.66, -0.059, 2.729, (95, 135, 118))
        for sign in (-1, 1):
            x = C + sign * 2.37
            pts = [
                (x, -C - 3.66, 2.728),
                (x, -C + 3.66, 2.728),
                (C, -C + 3.66, 3.779),
                (C, -C - 3.66, 3.779),
            ]
            a.face(pts if sign > 0 else pts[::-1], (121, 155, 148))
    far = a.save(folder)
    atomic_write_json(folder / "far.json", far)


def build(folder, kind):
    sig = fingerprint(
        [
            kind,
            code_digest("public"),
            sha256_file(Path(__file__)),
            sha256_file(Path(__file__).with_name("crossing.py")),
        ]
    )
    root = folder / sig[:16]
    proof = root / "garden.json"
    if proof.exists():
        receipt = read(proof)
        if receipt["key"] != sig or any(
            sha256_file(root / name) != sha for name, sha in receipt["files"].items()
        ):
            raise ValueError(f"Verify garden assets in {root}")
        return root
    from ..master import populate, save
    import bpy

    install_palette()
    MATERIALS.update(
        {
            "Plant.Bark": ("645143", 0.89, 0, "wood"),
            "Plant.Leaves": ("ffffff", 0.86, 0, None),
            "Foam": ("bee9ef", 0.14, 0.22, None),
            "Pool": ("429296", 0.24, 0.19, "stone"),
            "Copper": ("387e6b", 0.72, 0.27, "stone"),
            "Lawn": ("73923f", 0.98, 0, "stone"),
        }
    )
    maps = folder / ("maps-" + code_digest("public")[:16])
    if not (maps / "complete.json").exists():
        generate(maps)
        atomic_write_json(
            maps / "complete.json", {f.name: sha256_file(f) for f in maps.glob("*.png")}
        )
    if any(sha256_file(maps / k) != v for k, v in read(maps / "complete.json").items()):
        raise ValueError("Check garden tiles")
    root.mkdir(exist_ok=True, parents=True)
    s, c = park(kind)
    populate(s, maps)
    finish(c, root)
    bpy.data.materials["Glazing"].node_tree.nodes["Principled BSDF"].inputs[
        "Alpha"
    ].default_value = 0.31
    save(root, 1.0)
    path = root / "street.glb"
    (root / "building.glb").replace(path)
    restore_tangents(path)
    atomic_write_json(
        root / "street.json",
        dict(
            glb_sha256=sha256_file(path),
            **stats(parse_glb_chunks(path)[0]),
            length=SIDE,
            lots=[],
        ),
    )
    batch(root)
    cheap(root, kind)
    names = ["master.blend", "block.json", "block.glb", "far.json", "far.glb"]
    atomic_write_json(
        proof, dict(key=sig, kind=kind, files={n: sha256_file(root / n) for n in names})
    )
    return root


def add(tiles, files, directory):
    for asset in tiles["assets"]:
        if asset["far"] != "garden":
            continue
        i, j = (int(v) for v in asset["id"].split(".court")[0][1:].split("."))
        kind = TYPES[(i + 2 * j + 1) % 3]
        asset.update(
            far=kind + ".low",
            block=kind + ".high",
            parents=[asset["id"].split(".court")[0] + s for s in "SENW"],
        )
        if asset["far"] in files:
            continue
        base = build(directory / "greens", kind)
        files[asset["far"]] = base / "far.glb"
        files[asset["block"]] = base / "block.glb"
