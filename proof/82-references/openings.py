"""Measure proposed openings in the original rough projections, independently of the UI."""

import argparse
import json
import numpy as np
from PIL import Image

from bank import HERE, REVIEW, filehash, read
from reference_views import load
from footprint import COLOURS


def measure(grid, box, opening, drop):
    x, y, w, h = box
    # Integer thousandths of the projected height. Test pixel centres and use
    # half-open intervals on shared edges. Neither pose nor body width is fitted.
    u = (np.arange(grid.shape[1], dtype="int64") * 2 + 1 - 2 * x - w) * 500
    v = (np.arange(grid.shape[0], dtype="int64")[:, None] * 2 + 1 - 2 * y) * 500
    if opening == "v":
        tip = h * 10 * drop
        span = tip - h * 190
        delta = tip - v
        limit = h * 50 * delta
        window = (
            (delta > 0) & (delta <= span) & (-limit <= u * span) & (u * span < limit)
        )
    elif opening == "hip":
        tip = h * 10 * drop
        span = h * 535 - tip
        delta = v - tip
        width = h * 70 * delta
        edge = h * 110
        outer = (u >= -edge) & (u < edge)
        slope = ((u + edge) * span < width) | ((edge - u) * span <= width)
        window = (delta >= 0) & (delta < span) & outer & slope
    else:
        raise ValueError("Choose v or hip")
    inside = window & (grid < 5)
    near = inside & (3 * delta < span)
    eligible = (grid == 1) | (grid == 2)
    return dict(
        total=int(inside.sum()),
        eligible=int((inside & eligible).sum()),
        repeated=int((inside & (grid == 2)).sum()),
        conflict=int((inside & (grid == 3)).sum()),
        blue=int((inside & (grid == 4)).sum()),
        missing=int((inside & (grid == 0)).sum()),
        atTip=int(near.sum()),
        usableTip=int((near & eligible).sum()),
    )


def frame_map(record):
    path = REVIEW / record["images"]["eight"]
    if filehash(path) != path.stem:
        raise ValueError("Changed coverage map")
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    # Index by the unique red channel and verify both remaining channels too.
    palette = np.vstack([COLOURS, np.array([14, 21, 24], dtype=np.uint8)])
    codes = np.full(256, -1, dtype=np.int16)
    codes[palette[:, 0]] = np.arange(len(palette))
    grid = codes[rgb[:, :, 0]]
    if np.min(grid) < 0 or not np.array_equal(palette[grid], rgb):
        raise ValueError("Unknown false colour")
    return grid


def study(stamp):
    row = load(stamp)
    data = {}
    for angle in ["Front", "Rear"]:
        frame = row["frames"][angle]
        grid = frame_map(frame)
        tests = [("hip", 44), ("hip", 49)]
        if angle == "Front":
            tests.extend([("v", 26), ("v", 31)])
        data[angle] = {k + str(d): measure(grid, frame["box"], k, d) for k, d in tests}
    return dict(key=stamp, **data)


def collect(controls=False):
    selected = read(HERE / "cast.json")["subjects"]
    inputs = {n: s["coverage"]["key"] for n, s in selected.items()}
    if controls:
        inputs.update({k: v["key"] for k, v in read(HERE / "footprint.json").items()})
    return {k: study(stamp) for k, stamp in inputs.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--controls", action="store_true", help="Include three archived Orla studies"
    )
    print(json.dumps(collect(cli.parse_args().controls), indent=2))
