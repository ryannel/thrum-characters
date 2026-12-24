"""Cross-light comparisons of the connected skin using the same fitted physical camera."""

import argparse
from copy import copy
from PIL import Image
import numpy as np
from target import SUBJECT, read, read_fields, HOME, FIT, write
from tiles import make_frame, SHAPE, CROPS
from tile_check import reference, summary, disagreement
from bind import load
from multires import limit
from harness.patch import crop_transform
from harness.orbit import rotate
from base import unit, normals, triangles
from raster import interp
from studio import image, save, board


def camera(parent, box, size, shape=SHAPE):
    lens = copy(parent)
    lens.centre, lens.pitch = crop_transform(parent, box, size, shape[::-1])
    lens.size = shape[::-1]
    return lens


def meshes(paths, level):
    out = []
    for src in paths:
        layer = src / f"level{level}.npz"
        with np.load(layer, allow_pickle=False) as data:
            q = data["q"]
            v = limit(data["v"], q)
        out.append((v, triangles(q), normals(v, q).astype("f")))
    return out


def draw(mesh, lens, cam):
    v, t, n = mesh
    hit, b, z = lens.raster(v, t, cam)
    ok = hit >= 0
    nr = np.zeros((*ok.shape, 3), dtype="f")
    nr[ok] = unit(interp(n, t, hit[ok], b[ok])) @ rotate(cam[None])[0].T
    return hit, b, z * 1000, nr, 0.001 / lens.pitch


def render(surfaces, view, cam, fields, bank, parts, lights):
    original, regions = make_frame(view.name, bank)
    result = []
    report = {}
    for part in parts:
        box = regions[part]
        ref = original.crop(tuple(box)).resize(SHAPE[::-1], Image.Resampling.LANCZOS)
        lens = camera(view, box, original.size)
        broad, ok, mask, excl = reference(fields, box, original.size)
        base = np.where(
            excl[:, :, None], [0.13, 0.37, 0.57], [0.866, 0.822, 0.752]
        ).astype("f")
        stats = []
        samples = []
        for m in surfaces:
            buf = draw(m, lens, cam)
            seen = buf[0] >= 0
            stats.append(
                dict(
                    iou=float((seen & mask).sum() / (seen | mask).sum()),
                    degrees=summary(disagreement(broad, buf[3])[seen & ok]),
                )
            )
            samples.append([image(buf, light=light, base=base) for light in lights])
        for i in range(len(lights)):
            result.append([ref] + [r[i] for r in samples])
        report[part] = stats
    return result, report


def make(sources, parts, views, level, lights, tag, labels, width):
    bank = read(HOME / "lock.json")
    fit, p = load()
    active = meshes([HOME / s for s in sources], level)
    out = HOME / "review"
    reg = {}
    for key in views:
        view = next(ob for ob in fit.views if ob.name == key)
        rows, reg[key] = render(
            active, view, p[fit.chunk[key]], read_fields(key), bank, parts, lights
        )
        print(key, reg[key], flush=True)
        for i, part in enumerate(parts):
            stack = board(
                rows[i * len(lights) : (i + 1) * len(lights)],
                title=f"{SUBJECT.title}            {key}     •      {part}                clay    /    one camera",
                labels=["Reference"] + (labels or sources),
            )
            save(stack, out / f"{tag}-{key}-{part}.jpg", w=width)
    write(
        out / (tag + ".json"),
        dict(sources=sources, lights=lights, level=level, views=reg),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("sources", nargs="+")
    cli.add_argument("--parts", nargs="+", default=["knees"], choices=CROPS)
    cli.add_argument("--views", nargs="+", default=["front"], choices=FIT)
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--lights", nargs="+", type=int, default=[-65, 52])
    cli.add_argument("--tag", required=True)
    cli.add_argument("--labels", nargs="+")
    cli.add_argument("--width", type=int, default=1680)
    make(**vars(cli.parse_args()))
