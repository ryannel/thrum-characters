"""Save a fixed secondary calibration. Keep previous cameras unchanged."""

import argparse
from time import monotonic
import numpy as np
from harness.neutral_fields import align
from harness.side_lens import UpperFace
from inspection.records import checksum, signature
from cache100 import verify, valid
from profile_check import pack, lenses
from archive101 import CACHE
from target import read, write, HOME
from face_angles import recorded
from targets100 import source
from harness.cranial import landmarks
from harness.elastic import limit_operator
from base import triangles
from take100 import portrait_layout
from registered import registered
from inspection.plane import Plane
from conform import mirror, EAR_ROOT, EAR_RIM, LID


def run(source_tag, label, records="angles", width=480):
    start = monotonic()
    path = CACHE / valid(source_tag) / "trial.json"
    rec = read(path)
    if "parent" in rec:
        raise ValueError("Use unrefined, side-only initialization")
    cams = lenses(source_tag, records)
    spec, d, _ = recorded(records)
    out = CACHE / valid(label)
    if not 240 <= width <= 1280 or width % 4:
        raise ValueError("Check resolution")
    out.mkdir()
    with np.load(HOME / valid(rec["geometry"]) / "initial.npz") as a:
        p = a["v"] * 1000
        q = a["q"]
    if not np.array_equal(q, d["q"]):
        raise ValueError("Check neutral surface")
    pts = limit_operator(q, len(p)) @ p
    tri = triangles(q)
    anchor = pts[[474, 493]].mean(0)
    pivot = anchor + [0.0, 55.0, -62.0]
    book = dict(
        records=records,
        baseline=rec["baseline"],
        geometry=rec["geometry"],
        mesh=rec["mesh"],
        parent=source_tag,
        parent_hash=checksum(path),
        width=width,
        sides={},
    )
    for k, c in cams.items():
        r = spec["records"][k]
        if verify(r["rest"])["sha"] != r["photo"]:
            raise ValueError("Check neutral source")
        _, xy, _ = source(r["rest"])
        if signature(xy.tolist()) != rec["markers"][k]:
            raise ValueError("Neutral features changed")
        foreground = portrait_layout(r["rest"], width=width)["foreground"]
        shape = foreground.shape[::-1]
        plane = Plane(
            (c.size - 1.0) * 0.5,
            r["pitch"],
            shape,
            float(r["pitch"] * c.size[0] / width),
        )
        measurements, _ = registered(plane, r["rest"], np.eye(2, 3))
        rig = UpperFace(
            c, landmarks(), pts, tri, foreground, xy, pivot, r["pitch"], anchor[1]
        )
        z = np.arange(len(pts)) if c.R[2, 0] > 0 else mirror()
        ear = pts[z[np.array(EAR_ROOT + EAR_RIM)]].mean(0) + [0.0, 0.0, 9.0]
        eye = pts[z[LID]].mean(0)
        x, h = align(rig, plane, measurements[0])
        cam = rig.calc(x)
        rows = [
            [rig.evaluate(a, plane, ref, eye, ear) for a in (np.zeros(6), x)]
            for ref in measurements
        ]
        book["sides"][k] = dict(
            source=r["photo"],
            selected=1,
            candidates=rows[0],
            flipped=rows[1],
            lens=pack(cam),
            trace=h,
        )
        for group, r in zip(["initial", "refined"], rows[1]):
            print(
                k,
                group,
                np.round(
                    [
                        r["yaw"],
                        r["upper"]["angle"],
                        r["orbit"]["angle"],
                        r["upper"]["depth_mad"],
                        r["outline_rms"],
                        r["landmark_rms"],
                    ],
                    2,
                ),
                flush=True,
            )
    book["seconds"] = round(monotonic() - start, 2)
    write(out / "trial.json", book)
    print(label, book["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source_tag")
    cli.add_argument("label")
    cli.add_argument("--records", default="angles")
    cli.add_argument("--width", type=int, default=480)
    run(**vars(cli.parse_args()))
