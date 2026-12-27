"""Common corner pavement, crossing and back court for four rotating terraces."""

from pathlib import Path
import math
import numpy as np
from .proxy import Atlas
from .plan import Plan
from .compile import build_one, code_digest, fingerprint, cache_hit
from .cell import batch
from .neighbourhood import coarse
from .district import RUN, WIDTH
from ..surfaces import generate
from ...receipts import atomic_write_json, sha256_file

RETURN = 20.0
SIDE = RUN + RETURN
PITCH = SIDE + WIDTH
KERB = 3.3
STRIP = 1.625


def corner(folder):
    """Reuse the actual 20 m end pavement along each return."""
    key = dict(market_seed=639)
    p = Plan(dict(id="Road", length=RETURN, public_space=key), 0, "public")
    signature = fingerprint([p.lot, p.mode, code_digest(p.mode)])
    source = folder / ("road-" + signature[:16])
    info = cache_hit(source, signature)
    if not info:
        maps = source / "maps"
        generate(maps)
        info = build_one(p, source, maps, signature, road_length=RETURN)
    from .package import merge

    summary = merge([(source / "building.glb", 0)], folder / "street.glb")
    summary.update(length=RETURN, lots=[dict(mode="public")])
    atomic_write_json(folder / "street.json", summary)
    batch(folder)
    a = Atlas(np.zeros((400, 512, 3), np.uint8), None)
    a.walls(0, RETURN, -KERB, 0, -0.17, 0, (178, 167, 151))
    a.walls(0, RETURN, -WIDTH / 2, -KERB, -0.17, -0.125, (93, 92, 91))
    a.walls(9.92, 10.08, -2.69, -2.53, 0.0, 4.14, (41, 44, 40))
    a.walls(9.71, 10.29, -2.9, -2.32, 4.14, 4.72, (231, 208, 175))
    coarse(a, key, RETURN)
    result = a.save(folder)
    atomic_write_json(folder / "far.json", dict(**result, source=summary["glb_sha256"]))


class Ground(Atlas):
    """All dimensions in world X/Z with an independent elevation, positive up."""

    def __init__(self):
        super().__init__(np.zeros((420, 512, 3), np.uint8), None)

    def box(self, x0, z0, x1, z1, lo, hi, rgb):
        self.walls(
            float(x0), float(x1), -float(z1), -float(z0), float(lo), float(hi), rgb
        )

    def disc(self, x, z, r, bottom, top, color, n=12):
        def loop(y):
            return [
                (
                    x + math.cos(math.tau * i / n) * r,
                    -z + math.sin(math.tau * i / n) * r,
                    y,
                )
                for i in range(n)
            ]

        a, b = loop(bottom), loop(top)
        for j in range(len(a)):
            self.face([a[j - 1], a[j], b[j], b[j - 1]], color)
        self.face(b, color)

    def write(self, folder, label):
        out = folder / label
        out.mkdir(exist_ok=True, parents=True)
        record = self.save(out)
        atomic_write_json(out / "far.json", record)
        return out / "far.glb"


def junction(folder):
    a = Ground()
    asphalt = (94, 93, 91)
    iron = (39, 46, 45)
    white = (210, 201, 181)
    a.box(0, 0, WIDTH, WIDTH, -0.24, -0.125, asphalt)
    for sx in (0, WIDTH - KERB):
        for sz in (0, WIDTH - KERB):
            a.box(sx, sz, sx + KERB, sz + KERB, -0.125, -0.014, (121, 115, 105))
            for ix in range(4):
                for iz in range(4):
                    x, z = sx + ix * KERB / 4, sz + iz * KERB / 4
                    a.box(
                        x + 0.004,
                        z + 0.004,
                        x + KERB / 4 - 0.004,
                        z + KERB / 4 - 0.004,
                        -0.02,
                        0.0,
                        (185, 173, 155) if (ix + iz) % 3 else (178, 166, 153),
                    )
            x, z = (
                (0.422 if sx else -0.422) + (sx if sx else KERB),
                (0.422 if sz else -0.422) + (sz if sz else KERB),
            )
            for radius, low, high, tint in [
                (0.136, 0.0, 0.162, iron),
                (0.084, 0.162, 0.838, iron),
                (0.087, 0.656, 0.741, white),
                (0.105, 0.838, 0.915, iron),
            ]:
                a.disc(x, z, radius, low, high, tint, 10)
    for line in (STRIP, WIDTH - STRIP):
        for i in range(15):
            distance = 4.0 + i * (WIDTH - 8.0) / 14
            a.box(
                line - 1.10,
                distance - 0.237,
                line + 1.10,
                distance + 0.237,
                -0.13,
                -0.116,
                white,
            )
            a.box(
                distance - 0.237,
                line - 1.1,
                distance + 0.237,
                line + 1.1,
                -0.13,
                -0.116,
                white,
            )
    return a.write(folder, "intersection")


def threshold(folder):
    a = Ground()
    # One row owns both halves of each painted stripe.
    for j in range(15):
        x = (j + 0.47) * SIDE / 15
        a.box(
            x - 0.985,
            WIDTH / 2 - 0.068,
            x + 0.985,
            WIDTH / 2 + 0.068,
            -0.128,
            -0.115,
            (205, 202, 184),
        )
    return a.write(folder, "line")


def fringe(folder):
    a = Ground()
    a.box(0, WIDTH / 2, SIDE, WIDTH - KERB, -0.24, -0.125, (95, 94, 93))
    a.box(0, WIDTH - KERB, SIDE, WIDTH, -0.24, 0.0, (176, 166, 151))
    return a.write(folder, "edge")


def court(folder):
    """Semi-private service court, ring of paving, paths, planted beds and grass."""
    a = Ground()
    ground = (159, 151, 134)
    stone = (181, 172, 157)
    lawn = (112, 131, 75)
    edging = (139, 115, 90)
    a.box(0, 0, SIDE, SIDE, -0.24, -0.029, ground)
    c = SIDE * 0.5
    # Leave a lane along the inside of the houses, including corners.
    for dx in (-9.45, 1.3):
        for dz in (-9.45, 1.3):
            x, z = c + dx, c + dz
            a.box(x, z, x + 8.15, z + 8.15, -0.04, 0.082, edging)
            a.box(x + 0.12, z + 0.12, x + 8.03, z + 8.03, 0.081, 0.137, lawn)
            for px, pz in [(x + 0.762, z + 0.762), (x + 7.385, z + 7.385)]:
                a.disc(px, pz, 0.47, 0.136, 0.678, (75, 105, 62), 9)
    for i in range(16):
        lo = c - 10.4 + i * 1.3
        a.box(lo + 0.008, c - 1.17, lo + 1.292, c + 1.17, -0.044, 0.003, stone)
        if i not in (7, 8):
            a.box(c - 1.17, lo + 0.008, c + 1.17, lo + 1.292, -0.044, 0.003, stone)
    a.disc(c, c, 1.066, 0.004, 0.293, edging, 20)
    a.disc(c, c, 0.962, 0.293, 0.48, stone, 20)
    a.disc(c, c, 0.843, 0.48, 0.485, (70, 129, 130), 20)
    a.disc(c, c, 0.21, 0.485, 1.152, edging, 10)
    a.disc(c, c, 0.437, 1.152, 1.239, stone, 16)
    return a.write(folder, "court")


def kit(folder):
    folder.mkdir(exist_ok=True, parents=True)
    corner(folder)
    return dict(
        cross=junction(folder),
        stripe=threshold(folder),
        edge=fringe(folder),
        garden=court(folder),
        kerb=folder / "far.glb",
        corner=folder / "block.glb",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print({k: sha256_file(p) for k, p in kit(parser.parse_args().out).items()})
