"""Evaluate the old, privately labelled oral tests without modifying any input."""

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from cache100 import ROOT, read, valid
from oral_labels import profile_enamel, oblique_enamel, separate_enamel
from inspection.records import checksum, signature
import argparse

CACHE = ROOT / ".cache/review101"
FIT = ("mara", "ivar")
VALIDATE = ("ren",)
SHEETS = ("lips-0", "lips-1", "lips-2", "rim-oblique", "rim-profile")
MIRRORS = ("original", "mirror")


@dataclass
class Sample:
    name: str
    rgb: np.ndarray
    labels: object
    sha: str
    actor: str
    view: str
    pose: str


def prepared(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def samples(names=FIT + VALIDATE):
    if not set(names).issubset(FIT + VALIDATE):
        raise ValueError("Development plates only")
    for actor in names:
        folder = ROOT / "sources" / actor / "performance"
        for stem in SHEETS:
            files = [
                folder / (stem + suffix) for suffix in (".png", "-mask.png", ".json")
            ]
            key = [checksum(f) for f in files]
            image = cv2.resize(
                prepared(files[0]), (2048, 2048), interpolation=cv2.INTER_AREA
            )
            raw = cv2.resize(
                prepared(files[1]), (2048, 2048), interpolation=cv2.INTER_NEAREST
            )
            all_ids = (raw > 128).astype("B") @ np.uint8([1, 2, 4])
            for expr, box in read(files[2]).items():
                if box.get("mirror"):
                    continue
                x, y, r, b = box["cell"]
                lab = all_ids[y:b, x:r].copy()
                photo = image[y:b, x:r].copy()
                view = "front"
                if stem == "rim-profile":
                    lab = profile_enamel(lab, photo)
                    view = "profile"
                elif stem == "rim-oblique":
                    lab = oblique_enamel(lab, photo)
                    view = "turn"
                else:
                    lab, _ = separate_enamel(lab, photo)
                rgb = cv2.resize(photo, (600, 400), interpolation=cv2.INTER_AREA)
                label = cv2.resize(lab, (600, 400), interpolation=cv2.INTER_NEAREST)
                yield Sample(
                    valid("_".join((actor, view, expr.lower()))),
                    rgb,
                    label,
                    signature([key, box]),
                    actor,
                    view,
                    expr,
                )


def data(s, side):
    if side not in MIRRORS:
        raise ValueError(side)
    if side == "mirror":
        return np.ascontiguousarray(s.rgb[:, ::-1])
    return s.rgb


def field_path(label, s, side):
    return CACHE / "descriptors" / valid(label) / valid(s.name) / (side + ".npz")


def extract(sensor, label, batch):
    from time import monotonic

    start = monotonic()
    keys = set()
    for i, s in enumerate(batch):
        if s.name in keys:
            raise ValueError("Duplicate sample")
        keys.add(s.name)
        for side in MIRRORS:
            sensor.cached(field_path(label, s, side), data(s, side))
        if i % 10 == 0:
            print(i, s.name, round(monotonic() - start, 1), flush=True)
    print("verified", len(keys), round(monotonic() - start, 2), flush=True)


def encoder(threads=4):
    import torch

    torch.set_num_threads(threads)
    from inspection.sam import Sensor

    return Sensor(CACHE / "models/sam21small")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    a = cli.parse_args()
    extract(encoder(), a.label, samples())
