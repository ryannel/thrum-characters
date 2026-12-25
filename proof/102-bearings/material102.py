"""Known material tracks from the reopened 3D control. No fitting or inference."""

from time import monotonic
import argparse
import numpy as np
from correspond import BASE, ORDER, checksum, write, valid, read
from truth102 import Rig
from inspection.regions import head_regions
from inspection.projection import directions
from inspection.ray_support import toward
from face_angles import recorded
from conform import LID, mirror

CONTROLS = {"still": "calm2", "grin": "clay2", "open": "clayaa"}
NAMES = {
    2: "sclera",
    3: "iris",
    4: "pupil",
    5: "upper",
    6: "lower",
    7: "tongue",
    8: "gum",
}


def regions(rig):
    _, data, _ = recorded("angles")
    p = data["limit"]
    mouth = p[[474, 493]].mean(0)
    eyes = np.array([p[i].mean(0) for i in [mirror()[LID], LID]])
    low = np.full(len(rig.v), 99)
    high = np.zeros(len(rig.v), int)
    np.minimum.at(low, rig.t, rig.part[:, None])
    np.maximum.at(high, rig.t, rig.part[:, None])
    b = head_regions(rig.v, (low == high) & (low == 1), mouth, eyes)
    names = list(b.names)
    ids = b.ids.copy()
    for i, k in NAMES.items():
        names.append(k)
        ids[(low == high) & (low == i)] = len(names)
    return ids, b.anchor, names


def frame(rig, k, n):
    c = rig.cams[k]
    front = (n * toward(c, rig.v)).sum(1) > 0.25
    # Test the whole occluding mesh, including different parts of the
    # teeth. Recover the point to 10 microns or leave its status unknown.
    p = c.project(rig.v)
    ids = np.flatnonzero(front)
    recovered, f = rig.back(k, p[ids, :2])
    visible = np.zeros(len(front), bool)
    visible[ids] = (f >= 0) & (np.linalg.norm(rig.v[ids] - recovered, axis=1) < 0.01)
    return dict(p=p.astype("f"), n=(n @ c.R.T).astype("f"), visible=visible)


def run(tag):
    out = BASE / valid(tag)
    out.mkdir()
    start = monotonic()
    rows = {}
    for mode, origin in CONTROLS.items():
        rig = Rig(origin)
        m = read(BASE / origin / "control.json")["identity"]
        if mode == "still":
            t = rig.t
            part = rig.part
            ids, anchor, names = regions(rig)
            asset = m["asset"]
        if not (
            np.array_equal(t, rig.t)
            and np.array_equal(part, rig.part)
            and asset == m["asset"]
        ):
            raise ValueError("Check evaluated mesh against neutral")
        n = directions(rig.v, t)
        for k in ORDER:
            values = frame(rig, k, n)
            sel = values["visible"]
            file = out / (mode + "_" + k + ".npz")
            with file.open("xb") as fd:
                np.savez_compressed(fd, ids=ids, anchor=anchor, **values)
            rows[file.name] = dict(
                sha=checksum(file),
                identity=m,
                total=int(sel.sum()),
                base=int((sel & anchor).sum()),
                upper=int((sel & (ids == 1 + names.index("upper"))).sum()),
            )
            print(
                file.name,
                rows[file.name]["total"],
                rows[file.name]["base"],
                rows[file.name]["upper"],
                flush=True,
            )
        del rig
    seconds = round(monotonic() - start, 3)
    write(
        out / "tracks.json", dict(actor=asset, areas=names, rows=rows, seconds=seconds)
    )
    print(tag, seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(**vars(cli.parse_args()))
