"""Show the head in each actual full-body exposure, at one input pixel per output pixel."""

import argparse
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

from cache100 import REVIEW, exact, folder, proof, read, valid, write
from sheet import board
from portraits import capture
from calipers import measure


def crop(key, size=(280, 320)):
    im = proof(key)
    w, h = size
    try:
        marks = capture(key, True)["marks"][:, :2] * im.size
        # The cheek centre changes less than the eye midpoint on a turn.
        x = (marks[234, 0] + marks[454, 0]) / 2
        y = (marks[468, 1] + marks[473, 1]) / 2
        ipd = round(float(np.linalg.norm(marks[473] - marks[468])), 1)
    except ValueError as err:
        if "Missing landmarks" not in str(err):
            raise
        rgb, _, p = measure(key)
        x, y = p[0, :2] / rgb.shape[1::-1] * im.size
        ipd = None
    x0 = round(float(np.clip(x - w * 0.5, 0, im.width - w)))
    y0 = round(float(np.clip(y - h * 0.50, 0, im.height - h)))
    box = (x0, y0, x0 + w, y0 + h)
    graph = read(folder(key) / "graph.json")
    seed = graph["sampler"]["inputs"]["seed"]
    return im.crop(box), dict(box=box, seed=seed, eye_distance_px=ipd)


def compare(keys, tag, cols, size=(280, 320), paired=False):
    if not keys or len(keys) % cols:
        raise ValueError("Provide complete rows")
    notes = {}
    rows, labels = [], []
    for i in range(0, len(keys), cols):
        seq = keys[i : i + cols]
        images = []
        for k in seq:
            im, notes[k] = crop(k, size)
            if paired:
                tile = Image.new(
                    "RGB", (size[0] + size[1] * 7 // 10, size[1]), (28, 38, 44)
                )
                tile.paste(
                    ImageOps.contain(proof(k), (tile.width - size[0] - 6, size[1])),
                    (0, 0),
                )
                tile.paste(im, (tile.width - size[0], 0))
                im = tile
            images.append(im)
        rows.append(images)
        labels.append(
            [str(notes[k]["seed"]) if k.startswith("lens") else k for k in seq]
        )
    sheet = board(rows, labels, "Krea 2    /    Faces from the full frames", size[1])
    out = BytesIO()
    sheet.save(out, "PNG")
    write(REVIEW / (valid(tag) + ".json"), notes)
    return exact(REVIEW / (valid(tag) + ".png"), out.getvalue())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("keys", nargs="+")
    cli.add_argument("--cols", type=int, default=4)
    cli.add_argument("--pair", action="store_true")
    args = cli.parse_args()
    print(compare(args.keys, args.tag, args.cols, paired=args.pair))
