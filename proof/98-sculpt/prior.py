"""Audit generated solids, then extract support only in the anatomical coordinate system."""

import sys
import time
import numpy as np
from target import HOME, HERE, read, write, digest
from studio import save, render, board

sys.path.insert(0, str(HERE.parent / "91-ovoxel"))
import score
from solid import LOWER


def generated(name, size=512):
    bank = HOME / "solid" / (name + str(size))
    if read(bank / "input.json")["input"] != digest(HOME / "lock.json"):
        raise ValueError("Mismatched turn")
    cache = bank / "oriented.npz"
    if (
        cache.exists()
        and cache.with_suffix(".json").exists()
        and read(cache.with_suffix(".json")).get("oriented") == digest(cache)
        and read(cache.with_suffix(".json"))["mesh"] == digest(bank / f"mesh{size}.npz")
    ):
        d = np.load(cache)
        return d["v"], d["f"]
    v, f = score.read(bank, size)
    info = score.stats(v, f)
    tri, fix = score.winding(v, f)
    print(name, info, fix, flush=True)
    np.savez(cache, v=v, f=tri)
    write(
        cache.with_suffix(".json"),
        dict(
            oriented=digest(cache),
            mesh=digest(bank / f"mesh{size}.npz"),
            stats=info,
            winding=fix,
        ),
    )
    return v, tri


def preview(part, size=512):
    t = time.monotonic()
    v, f = generated(part, size)
    review(v, f, part, HOME / "solid" / (part + str(size)) / "audit.jpg")
    print(round(time.monotonic() - t, 2), "s")


def review(v, f, part, output):
    print("extents", np.ptp(v, 0))
    scale = (1710 if part == "body" else (664 if part in LOWER else 285)) / np.ptp(
        v[:, 1]
    )
    v = (v - (v.min(0) + v.max(0)) / 2.0) * scale
    shape = (451, 754) if part == "body" else (428, 517)
    cells = []
    for yaw, pitch, lamp in [(0, 0, -38), (-38, -6, 38), (-90, 0, -35), (149, 12, 65)]:
        cells.append(
            render(
                v,
                f,
                [0, 0, 0],
                span=1.09 * np.ptp(v[:, 1]),
                size=shape,
                yaw=yaw,
                pitch=pitch,
                light=lamp,
            )
        )
    save(board([cells]), output)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("parts", choices=["body", "head", *LOWER], nargs="+")
    cli.add_argument("--size", type=int, choices=(512, 1024), default=512)
    args = cli.parse_args()
    for part in args.parts:
        preview(part, args.size)
