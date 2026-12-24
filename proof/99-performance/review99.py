"""Camera-aligned fields. A cheek is not a slice at constant absolute range."""

import argparse
import cv2
import numpy as np
from PIL import Image
from study99 import BANK, BASIC, measurement, photo, write
from studio import save, board
from base import unit


def sample(key, kind, coords):
    values = []
    for flip in ("raw", "flip"):
        a = measurement(key, kind + "_" + flip)
        im = a["value"]
        x, y, w, h, sw, sh = a["box"]
        uv = (
            (coords * [w, h] + [x, y]) * np.array(im.shape[1::-1]) / [sw, sh] - 0.5
        ).astype("f")
        values.append(
            cv2.remap(im, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        )
    return np.stack(values)


def sources(key, size=(520, 582)):
    w, h = size
    y, x = np.mgrid[:h, :w]
    uv = (np.stack([x, y], 2) + 0.5) / [w, h]
    norm = sample(key, "normal", uv)
    n = unit(norm.mean(0))
    point = sample(key, "pointmap", uv)
    z = point[:, :, :, 2]
    region = (((uv - [0.5, 0.57]) / [0.26, 0.32]) ** 2).sum(-1) < 1.0
    z0 = np.median(z[:, region], axis=1)
    zc = (z - z0[:, None, None]).mean(0)
    angle = np.degrees(np.arccos(np.clip(np.sum(norm[0] * norm[1], axis=2), -1, 1)))
    stats = dict(
        range=z0.tolist(),
        flip_disagreement=np.percentile(angle[region], [50, 90]).tolist(),
    )
    print(key, np.round(z0, 4), np.round(stats["flip_disagreement"], 2), flush=True)
    mask = (np.linalg.norm(norm, axis=3).mean(0) > 0.6) & (zc < 0.15)
    n = np.where(mask[:, :, None], n, 0)
    score = np.maximum(0.035, 0.22 + 0.82 * n @ np.array([-0.62, 0.43, 0.65]))
    clay = np.clip(
        (score[..., None] ** 0.52) * np.array([229.0, 218.0, 205.0]), 0.0, 255.0
    )

    def picture(c):
        return Image.fromarray(np.uint8(np.where(mask[:, :, None], c, [35, 42, 50])))

    depth = (212 - np.clip(zc * 1800.0, -37, 181))[:, :, None] * np.ones(3)
    return [
        photo(key).resize(size, Image.Resampling.LANCZOS),
        picture(127.5 * (1 + n)),
        picture(clay),
        picture(depth),
    ], stats


def main(args):
    rows, log = [], {}
    for key in args.names:
        row, log[key] = sources(key)
        rows.append(row)
    title = "Orla     /     E         •         performance observations"
    save(
        board(
            rows,
            ["Reference", "Surface normals", "Relit normals", "Relative depth"],
            title,
        ),
        BANK / (args.tag + ".jpg"),
        2000,
    )
    write(BANK / (args.tag + ".json"), log)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="*", default=BASIC)
    cli.add_argument("--tag", default="fields")
    main(cli.parse_args())
