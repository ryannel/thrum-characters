"""Cache genuinely observed material behind the deformable lip and cheek patch."""

from time import monotonic
import argparse
import numpy as np
from screens108 import OUT, valid, write, digest, grids, read, ARCH
from registered import performance
from mouth import material_rows, label_mesh
from inspection.projection import Screen
from depth_inputs import draw
from trace107 import load


def run(tag, travel="travel8", photo="other1", lens="cam_inspect1c7"):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    f, db = grids(photo)
    source, m = load(travel, "travel")
    work = {}
    band = None
    for act, pose in performance(source["host"], list(db), source["level"]):
        if pose.sha != source["master"]:
            raise ValueError("Check source")
        if band is None:
            band = material_rows(pose)
            near = np.all(abs(pose.neutral - m["anchor"]) < [66.0, 62.0, 74.0], axis=1)
            use = ((pose.part == 1) & near[pose.tri].any(1)) | (pose.part >= 5)
            idx, t = np.unique(pose.tri[use], return_inverse=True)
            if not np.array_equal(t.reshape(-1, 3), m["tri"]) or not np.array_equal(
                pose.source_indices[idx], m["ix"]
            ):
                raise ValueError("Mismatched oral patch")
            tri = pose.tri[~use]
            part = pose.part[~use]
        i = source["names"].index("target/" + act)
        if np.max(abs(pose.action[idx] - m["rest"] - m["d"][i])) > 0.001:
            raise ValueError("Pose mismatch")
        for k, z in db[act].items():
            h, b, d = draw(
                pose.action, tri, f.lenses[lens][k], z["affine"], z["rgb"].shape[1::-1]
            )
            s = Screen(h, b, d, None, np.where(h >= 0, part[h], 0))
            labels = label_mesh(s, tri, band)
            file = out / (act + "_" + k + ".npz")
            # Full depth permits nearer cheek surfaces to hide the interior.
            np.savez_compressed(file, depth=d.astype("f"), part=s.part, labels=labels)
            work[file.stem] = digest(file)
        print(act, round(monotonic() - tick, 2), flush=True)
    write(
        out / "outside.json",
        dict(
            files=work,
            motion=digest(ARCH / travel / "travel.json"),
            lens=lens,
            photo=digest(ARCH / photo / "other.json"),
            seconds=round(monotonic() - tick, 2),
        ),
    )


def outside(tag, source):
    out = OUT / valid(tag)
    d = read(out / "outside.json")
    if any(d[k] != source[k] for k in ["motion", "photo", "lens"]):
        raise ValueError("Exterior and patch must use the same poses and lenses")
    data = {}
    for k, item in d["files"].items():
        file = out / (valid(k) + ".npz")
        if digest(file) != item:
            raise ValueError("Exterior changed")
        with np.load(file) as h:
            data[k] = dict(h)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--travel", default="travel8")
    cli.add_argument("--photo", default="other1")
    cli.add_argument("--lens", default="cam_inspect1c7")
    run(**vars(cli.parse_args()))
