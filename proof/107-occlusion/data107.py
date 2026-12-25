"""Inputs with a fixed calibration and no image-space movement."""

from dataclasses import dataclass
import numpy as np
from cache100 import ROOT, valid, write, read, digest
from harness.stage import Lens, apply, invert
from inspection.records import signature
from raster import raster

OUT = ROOT / ".cache/review107"


@dataclass
class Source:
    root: object
    meta: dict
    images: dict
    poses: dict
    lenses: dict

    @property
    def order(self):
        return self.meta["order"]

    def arch(self, tag):
        p = self.poses[tag]
        return p["neutral"][p["points"]], p["t"], p["slot"][p["upper"]]

    def project(self, lens, view):
        return Frame(
            self.lenses[lens][view],
            self.images[view]["affine"],
            self.images[view]["mask"].shape[::-1],
        )


@dataclass
class Frame:
    lens: Lens
    affine: np.ndarray
    shape: tuple

    def project(self, v):
        q = self.lens.project(v)
        q[:, :2] = apply(invert(self.affine), q[:, :2])
        f = 1 - self.lens.inverse * q[:, 2]
        if (f <= 0).any():
            raise ValueError("Behind camera")
        q[:, 2] /= f
        return q

    def differential(self, v):
        return invert(self.affine)[:, :2] @ self.lens.differential(v)

    def labels(self, p, t, idx):
        hit, _, _ = raster(self.project(p), t, *self.shape)
        return np.where(hit < 0, 0, idx[hit])


def _file(file, pin):
    if digest(file) != pin:
        raise ValueError("Input file has changed")
    with np.load(file) as h:
        return dict(h)


def source(tag="fields1"):
    root = OUT / valid(tag)
    doc = read(root / "inputs.json")
    seal = doc["seal"]
    if (
        signature({k: v for k, v in doc.items() if k not in ("seal", "seconds")})
        != seal
    ):
        raise ValueError("Study receipt changed")
    images = {
        k: _file(root / (valid(k) + ".npz"), doc["observations"][k]["grid"])
        for k in doc["order"]
    }
    poses = {
        k: _file(root / (valid(k) + ".npz"), v["file"]) for k, v in doc["poses"].items()
    }
    cams = {
        k: {
            v: Lens(
                **{
                    attr: np.asarray(x) if isinstance(x, list) else x
                    for attr, x in values.items()
                }
            )
            for v, values in t["cameras"].items()
        }
        for k, t in doc["lenses"].items()
    }
    if not all(set(row) == set(images) for row in cams.values()):
        raise ValueError("Check calibration views")
    return Source(root, doc, images, poses, cams)
