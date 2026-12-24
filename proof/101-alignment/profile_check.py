"""Neutral camera experiment and conditional per-feature error floors.

Never rewrites a capture, plate, camera or action. The side lenses here
are separate hypotheses. A borrowed lens invalidates historical scores.
"""

import argparse
from functools import lru_cache
from dataclasses import asdict, replace
from time import monotonic
import numpy as np
from archive101 import CACHE
from target import read, write, HOME
from cache100 import verify, valid
from targets100 import source
from face_angles import recorded
from take100 import portrait_layout
from registered import registered
from harness.stage import Lens
from harness.side_lens import UpperFace, objective
from harness.elastic import limit_operator
from harness.cranial import landmarks
from inspection.plane import Plane
from inspection.ray_consistency import Track, Bundle
from inspection.records import checksum, signature
from base import triangles
from conform import mirror, EAR_ROOT, EAR_RIM, LID


def pack(c):
    return {k: np.asarray(u).tolist() for k, u in asdict(c).items()}


def lenses(tag, records):
    book = read(CACHE / valid(tag) / "trial.json")
    if book["records"] != records or book["baseline"] != checksum(
        HOME / valid(records) / "cameras.json"
    ):
        raise ValueError("Check original cameras")
    if book["mesh"] != checksum(HOME / valid(book["geometry"]) / "initial.npz") or set(
        book["sides"]
    ) != {"left", "right"}:
        raise ValueError("Check neutral calibration mesh or missing view")
    if "parent" in book and book["parent_hash"] != checksum(
        CACHE / valid(book["parent"]) / "trial.json"
    ):
        raise ValueError("Check upstream calibration")
    alternative = {}
    for k, item in book["sides"].items():
        values = {
            a: np.asarray(b) if np.ndim(b) > 0 else float(b)
            for a, b in item["lens"].items()
        }
        alternative[k] = Lens(**values)
    return alternative


@lru_cache(maxsize=4)
def mouth_center(records):
    return recorded(records)[1]["limit"][[474, 493]].mean(0)


def adjusted(shot, alternate, records="angles"):
    # Image, crop, masks and registration are kept fixed. If a method uses
    # a camera-projected neutral anchor it needs the new projection as well.
    if shot.bearing not in alternate:
        return shot
    c = alternate[shot.bearing]
    return replace(
        shot, camera=c, anchor=shot.plane.uv(c.project(mouth_center(records))[:2])
    )


def features(spec, data, cams, marks):
    pts = data["limit"]
    results = {}
    for i, j, sigma in landmarks():
        i, j = int(i), int(j)
        if sigma > 3.0:
            continue
        side = 0 if abs(pts[i, 0]) < 5.0 else np.sign(pts[i, 0])
        inputs = {
            k: Track(c, marks[k][j], spec["records"][k]["pitch"])
            for k, c in cams.items()
            if side * c.R[2, 0] > -0.24
        }
        results[str(j)] = dict(
            vertex=i, **Bundle(inputs, pts[i]).diagnose(omit=j in (61, 291, 33, 263))
        )
    return results


def run(label, records="angles", geometry="aligned", width=640):
    start = monotonic()
    if width < 256 or width > 1536:
        raise ValueError("Use widths in [256,1536]")
    out = CACHE / valid(label)
    path = HOME / valid(geometry) / "initial.npz"
    spec, data, cams = recorded(records)
    with np.load(path, allow_pickle=False) as base:
        p = base["v"] * 1000
        q = base["q"]
    if not np.array_equal(q, data["q"]):
        raise ValueError("Need shared topology")
    pts = limit_operator(q, len(p)) @ p
    tri = triangles(q)
    anchor = pts[[474, 493]].mean(0)
    pivot = anchor + [0.0, 55.0, -62.0]
    markers = {}
    book = dict(
        records=records,
        baseline=checksum(HOME / valid(records) / "cameras.json"),
        geometry=geometry,
        mesh=checksum(path),
        width=width,
        sides={},
    )
    out.mkdir()
    fitted = cams.copy()
    for name, c in cams.items():
        r = spec["records"][name]
        if verify(r["rest"])["sha"] != r["photo"]:
            raise ValueError("Changed observation")
        _, xy, _ = source(r["rest"])
        markers[name] = xy
        if name not in ("left", "right"):
            continue
        z = np.arange(len(pts)) if name == "left" else mirror()
        ear = pts[z[np.array(EAR_ROOT + EAR_RIM)]].mean(0) + [0.0, 0.0, 9.0]
        eye = pts[z[LID]].mean(0)
        foreground = portrait_layout(r["rest"], width=width)["foreground"]
        shape = foreground.shape[::-1]
        if abs(shape[0] * c.size[1] / c.size[0] - shape[1]) > 0.001:
            raise ValueError("Choose a width matching the aspect ratio")
        plane = Plane(
            (c.size - 1.0) * 0.5,
            r["pitch"],
            shape,
            float(r["pitch"] * c.size[0] / width),
        )
        measurements, rgb = registered(plane, r["rest"], np.eye(2, 3))
        rig = UpperFace(
            c, landmarks(), pts, tri, foreground, xy, pivot, r["pitch"], anchor[1]
        )
        values = []
        for x in rig.candidates():
            a = rig.evaluate(x, plane, measurements[0], eye, ear)
            a["loss"] = objective(a)
            values.append(a)
            print(
                name,
                np.round(
                    [
                        a["yaw"],
                        a["landmark_rms"],
                        a["outline_rms"],
                        a["upper"]["angle"],
                        a["orbit"]["angle"],
                        np.linalg.norm(a["ear"]["shift"]),
                        a["loss"],
                    ],
                    2,
                ),
                flush=True,
            )
        index = int(np.argmin([r["loss"] for r in values]))
        checks = []
        for i in [0, index]:
            checks.append(
                rig.evaluate(
                    np.array(values[i]["parameters"]), plane, measurements[1], eye, ear
                )
            )
        fitted[name] = rig.calc(np.array(values[index]["parameters"]))
        book["sides"][name] = dict(
            source=r["photo"],
            selected=index,
            candidates=values,
            flipped=checks,
            lens=pack(fitted[name]),
        )
        print("chosen", name, index, round(values[index]["yaw"], 2))
    book["markers"] = {k: signature(x.tolist()) for k, x in markers.items()}
    for key, cameras in [("before", cams), ("after", fitted)]:
        check = features(spec, data, cameras, markers)
        write(out / (key + ".json"), check)
        print(
            key,
            "floors",
            [
                (j, round(check[j]["interval"][0], 2))
                for j in ("33", "263", "4", "61", "291", "152")
            ],
        )
    book["seconds"] = round(monotonic() - start, 2)
    write(out / "trial.json", book)
    print(label, book["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--records", default="angles")
    cli.add_argument("--geometry", default="aligned")
    cli.add_argument("--width", type=int, default=640)
    run(**vars(cli.parse_args()))
