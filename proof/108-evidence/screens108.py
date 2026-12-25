"""Reproject two performances without touching the camera or lining annotations."""

import argparse
from time import monotonic
import numpy as np
from cache100 import ROOT, valid, write, read, digest
from data107 import Frame, OUT as ARCH
from other107 import grids, ACTIONS
from registered import performance
from mouth import material_rows, label_mesh
from inspection.projection import Screen
from raster import raster
from depth_inputs import draw

OUT = ROOT / ".cache/review108"


def project(c, z, pose, band, states=True):
    frame = Frame(c, z["affine"], z["rgb"].shape[1::-1])
    t = pose.tri
    h, s, d = draw(pose.action, t, c, z["affine"], frame.shape)
    part = np.where(h >= 0, pose.part[h], 0)
    labels = label_mesh(Screen(h, s, d, None, part), t, band)
    out = {"labels": labels, "part": part}
    if states:
        v = frame.project(pose.neutral)
        hit, _, _ = raster(v, t, *frame.shape)
        out["rest"] = np.where(hit >= 0, pose.part[hit], 0)
    return out


def capture(tag, masters, photo="other1", lens="cam_inspect1c7", level=2):
    if len(set(masters)) != len(masters):
        raise ValueError("Repeated file")
    out = OUT / valid(tag)
    out.mkdir()
    t0 = monotonic()
    f, db = grids(photo)
    res = {}
    for master in masters:
        records = {}
        band = None
        for act, pose in performance(valid(master), ACTIONS, level):
            if band is None:
                band = material_rows(pose)
            for k, z in db[act].items():
                name = valid(master + "_" + act + "_" + k)
                values = project(
                    f.lenses[lens][k], z, pose, band, k in ("left", "right")
                )
                file = out / (name + ".npz")
                np.savez_compressed(file, **values)
                records[name] = digest(file)
            print(master, act, len(records), round(monotonic() - t0, 2), flush=True)
        res[master] = dict(sha=pose.sha, files=records)
    write(
        out / "screens.json",
        dict(
            photo=photo,
            inputs=digest(ARCH / photo / "other.json"),
            lens=lens,
            level=level,
            masters=res,
            seconds=round(monotonic() - t0, 2),
        ),
    )


def load(tag):
    out = OUT / valid(tag)
    d = read(out / "screens.json")
    photo = valid(d["photo"])
    if digest(ARCH / photo / "other.json") != d["inputs"]:
        raise ValueError("Check observations")
    f, db = grids(photo)
    views = {}
    for master, row in d["masters"].items():
        views[master] = {}
        for act in db:
            for k in db[act]:
                file = out / (valid(master + "_" + act + "_" + k) + ".npz")
                if digest(file) != row["files"][file.stem]:
                    raise ValueError("Check stored projections")
                with np.load(file) as h:
                    views[master][(act, k)] = dict(h)
    return d, f, db, views


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("masters", nargs="+")
    cli.add_argument("--photo", default="other1")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--lens", default="cam_inspect1c7")
    capture(**vars(cli.parse_args()))
