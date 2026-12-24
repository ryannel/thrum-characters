"""Audit numerical precision on the same depth decoder before using its derivatives."""

import argparse
import numpy as np
import cv2
from tiles import fields, make_frame
from target import read, HOME, read_fields, write
from tile_check import reference, summary
from studio import save, board
from PIL import Image


def noise(z):
    return z - cv2.GaussianBlur(z, (0, 0), 1.2)


def view_map(z, ok):
    d = np.where(ok, noise(z), 0) * 1000
    values = np.stack([135 + 97 * d, 135 - 10 * d, 135 - 84 * d], axis=2)
    return Image.fromarray(
        np.uint8(np.clip(np.where(ok[:, :, None], values, [41, 47, 51]), 0, 255))
    ).resize((395, 527), Image.Resampling.LANCZOS)


def audit(parts, precisions, tag):
    name = "front"
    bank = read(HOME / "lock.json")
    original, regions = make_frame(name, bank)
    data = read_fields(name)
    report = {}
    rows = []
    for part in parts:
        box = regions[part]
        broad, ok, _, _ = reference(data, box, original.size)
        ok &= broad[:, :, 2] > 0.75
        images = []
        scores = {}
        for precision in precisions:
            a, b = [
                fields(bank, "pointmap", name, box, part, i, precision)[:, :, 2]
                for i in ("raw", "flip")
            ]
            active = ok & (a > 0) & (a < 4) & (b > 0) & (b < 4)
            valid = cv2.erode(active.astype("u1"), np.ones((17, 17), "u1")).astype(bool)
            g = a[valid].astype(float)
            h = b[valid].astype(float)
            A = np.column_stack([g, np.ones(len(g))])
            coef = np.linalg.lstsq(A, h, rcond=None)[0]
            levels = np.unique(g)
            e = abs(noise(a)[valid]) * 1000
            stats = dict(
                count=len(g),
                distinct=len(levels),
                step_mm=summary(np.diff(levels) * 1000),
                band_mm=summary(e),
                flip_mm=summary(abs(A @ coef - h) * 1000),
            )
            scores[precision] = stats
            print(part, precision, stats, flush=True)
            images.extend([view_map(z, valid) for z in (a, b)])
        rows.append(images)
        report[part] = scores
    write(HOME / "review" / (tag + ".json"), report)
    labels = [p + "    /    " + s for p in precisions for s in ("raw", "reflected")]
    save(
        board(
            rows,
            title="E     /     Difference from local blur at 1.2 px     •     depth",
            labels=labels,
        ),
        HOME / "review" / (tag + ".jpg"),
        w=1800,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--precisions", nargs="+", default=["float16", "float32"])
    cli.add_argument("--parts", nargs="+", default=["knees", "waist", "elbow_l"])
    cli.add_argument("--tag", default="numeric")
    audit(**vars(cli.parse_args()))
