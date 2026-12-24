"""What a finish edit does to inferred depth. Whole rectangular windows, no garment logic."""

import argparse
from io import BytesIO
import time
import numpy as np

from PIL import Image
from cache100 import ROOT, folder, verify, proof, digest, exact, write, read

import sys

sys.path.append(str(ROOT / "proof/98-sculpt"))
from tiles import network, PINS, INPUT, SHAPE


def area(size):
    w, h = size
    return [
        round(x) for x in (w / 2 - h * 0.18, h * 0.135, w / 2 + h * 0.18, h * 0.615)
    ]


def fetch(k, task):
    src = verify(k)
    base = folder(k) / "paired"
    data = base / (task + ".npz")
    record = read(data.with_suffix(".json"))
    if (
        record["source"] != src["sha"]
        or record["box"] != area(src["size"])
        or record["model"] != PINS[task][2]
        or record["sha"] != digest(data)
    ):
        raise ValueError(f"Stale {data}")
    with np.load(data, allow_pickle=False) as d:
        return np.stack((d["raw"], d["flip"]))


def acquire(keys, task, device):
    start = time.monotonic()
    model = None
    for k in keys:
        src = verify(k)
        path = folder(k) / "paired" / (task + ".npz")
        if not path.with_suffix(".json").exists():
            if model is None:
                model, env = network(
                    task, device, "float16" if device == "mps" else "float32"
                )
            box = area(src["size"])
            im = proof(k).crop(box).resize(INPUT, Image.Resampling.LANCZOS)
            t = time.monotonic()
            a = model(im, "raw")
            b = model(im, "flip")
            stream = BytesIO()
            np.savez_compressed(stream, raw=a, flip=b)
            exact(path, stream.getvalue())
            write(
                path.with_suffix(".json"),
                dict(
                    source=src["sha"],
                    box=box,
                    model=PINS[task][2],
                    sha=digest(path),
                    seconds=round(time.monotonic() - t, 3),
                    env=env,
                ),
            )
        values = fetch(k, task)
        print(k, task, values.shape, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("keys", nargs="+")
    cli.add_argument("--device", default="mps", choices=("mps", "cpu"))
    cli.add_argument("--run", choices=("normal", "pointmap"))
    args = cli.parse_args()
    if args.run:
        acquire(args.keys, args.run, args.device)
    else:
        for k in args.keys:
            for task in ("normal", "pointmap"):
                print(k, task, fetch(k, task).shape)
