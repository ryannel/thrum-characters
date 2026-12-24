"""Cross-check projection errors from upper-face image landmarks alone."""

import argparse
from time import monotonic
import numpy as np
from archive101 import CACHE
from target import read, write
from cache100 import verify, valid
from targets100 import source
from inspection.records import checksum
from inspection.camera_test import CameraTest
from source_geometry import points, ORDER

NOMINAL = dict(
    front=(0, 0, 0),
    low=(0, -26, 0),
    right45=(42, -3, 0),
    left=(-74, -5, 0),
    right=(74, -5, 0),
)

# Both halves of a zone stay on the same side of each split.
core = [168, 6, 197, 195, 5, 4, 1, 2, 8, 9, 151]
rhs = [
    33,
    133,
    173,
    246,
    130,
    70,
    105,
    107,
    46,
    52,
    55,
    193,
    122,
    3,
    51,
    45,
    115,
    98,
    97,
    49,
    48,
    209,
    50,
    101,
    116,
    117,
    118,
    127,
    234,
    162,
    21,
    54,
    103,
    67,
    109,
    468,
]
lhs = [
    263,
    362,
    398,
    466,
    359,
    300,
    334,
    336,
    276,
    282,
    285,
    417,
    351,
    248,
    281,
    275,
    344,
    327,
    326,
    279,
    278,
    429,
    280,
    330,
    345,
    346,
    347,
    356,
    454,
    389,
    251,
    284,
    332,
    297,
    338,
    473,
]


def bilateral(j):
    if j in core:
        return [j]
    return [j, lhs[rhs.index(j)]]


def facial(C):
    return sum([bilateral(i) for i in C], [])


def permitted(k, i):
    if k == "left":
        return i not in rhs
    if k == "right":
        return i not in lhs
    if k == "right45" and i in lhs:
        return rhs[lhs.index(i)] in [
            33,
            133,
            173,
            246,
            130,
            70,
            105,
            107,
            46,
            52,
            55,
            468,
        ]
    return True


TRAIN = facial(
    [
        6,
        197,
        195,
        5,
        4,
        8,
        9,
        133,
        173,
        246,
        130,
        70,
        105,
        107,
        46,
        52,
        55,
        51,
        45,
        115,
        97,
        49,
        122,
        193,
    ]
)
CONTROL = facial([1, 2, 33, 98])
OUTER = facial([116, 117, 127, 162, 151, 234, 118])


def regions(marks, ids):
    return {k: {str(i): p[i] for i in ids if permitted(k, i)} for k, p in marks.items()}


def solve(scene, marks, tooth, other, weight):
    def records(skip=None):
        data = regions(marks, TRAIN)
        if weight:
            for k, raw in tooth.items():
                data[k].update({j: v for j, v in raw.items() if j != skip})
        return data

    keys = sorted(set(t for m in tooth.values() for t in m))

    def fit(skip=None):
        w = {k: weight for k in keys if k != skip} if weight else {}
        return scene.calibrate(records(skip), w)

    cam, stats = fit()
    result = dict(
        camera=stats,
        train=scene.score(regions(marks, TRAIN), cam),
        control=scene.score(regions(marks, CONTROL), cam),
        outer=scene.score(regions(marks, OUTER), cam),
        mouth=scene.score(tooth, cam),
        bite=scene.score(other, cam),
    )
    if not weight:
        result["unseen"] = result["mouth"]["total"]["rms"]
        return result
    withheld = {}
    for j in keys:
        c, d = fit(j)
        # Keep every view in the protocol, including empty ones.
        q = {k: ({j: m[j]} if j in m else {}) for k, m in tooth.items()}
        withheld[j] = dict(test=scene.score(q, c)["total"], camera=d)
    result["held"] = withheld
    n = sum(v["test"]["n"] for v in withheld.values())
    result["unseen"] = float(
        np.sqrt(
            sum(v["test"]["rms"] ** 2 * v["test"]["n"] for v in withheld.values()) / n
        )
    )
    return result


def run(network, tag, profile=74.0):
    start = monotonic()
    path = CACHE / valid(network) / "network.json"
    old = read(path)
    reg = CACHE / valid(old["skull"]) / "pairs.json"
    if checksum(reg) != old["registration"]:
        raise ValueError("Check upper-head matches")
    paired = read(reg)
    out = CACHE / valid(tag)
    out.mkdir()
    marks = {}
    shapes = {}
    for k in ORDER:
        v = paired["pairs"][k]["tests"]["neutral"]
        r = verify(v["live"])
        if r["sha"] != v["live_sha"] or not v["reliable"]:
            raise ValueError("Check neutral")
        _, p, _ = source(v["live"])
        marks[k] = p
        shapes[k] = np.asarray(r["size"])
    tooth = points(old["photos"], "head", "smile")
    other = points(old["photos"], "head", "bite")
    other = {k: other.get(k, {}) for k in ORDER}
    eyes = marks["front"]
    scale = float(np.linalg.norm(eyes[468] - eyes[473]) / 63)
    center = {k: p[168] for k, p in marks.items()}
    table = []
    prior = {**NOMINAL, "left": (-profile, -5, 0), "right": (profile, -5, 0)}
    for f in [6500.0, 4400.0, 14000.0]:
        scene = CameraTest(shapes, prior, center, scale, f)
        for w in [0.0, 1.0, 2.0, 4.0]:
            res = solve(scene, marks, tooth, other, w)
            table.append(dict(focal=f, weight=w, **res))
            print(
                f,
                w,
                [
                    round(res[a]["total"]["rms"], 2)
                    for a in ("train", "control", "outer", "mouth", "bite")
                ],
                round(res["unseen"], 2),
                res["camera"]["bounds"],
                flush=True,
            )
    write(
        out / "audit.json",
        dict(
            version=1,
            network=network,
            source=checksum(path),
            nominal=prior,
            scale=scale,
            cases=table,
            seconds=round(monotonic() - start, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("network")
    cli.add_argument("tag")
    cli.add_argument("--profile", type=float, choices=(74.0, 90.0), default=74.0)
    run(**vars(cli.parse_args()))
