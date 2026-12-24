"""Anatomical contact after reopening Blender, including internal components."""

import argparse
import time
from target import SUBJECT, HOME, write, digest
from inspect_master import evaluated, open_file
from harness.contact import crossings
import numpy as np
from collections import Counter


def codes(region):
    return np.select(
        [region == 0, region < 4, np.isin(region, [4, 6])],
        ["skin", "globe", "teeth"],
        default="tongue",
    )


def components(v, tri, r):
    i = np.unique(tri)
    map = np.searchsorted(i, tri)
    pairs = crossings(v[i] * 0.001, map)
    tags = codes(r)
    count = Counter()
    for a, b in pairs:
        if tags[a] == tags[b] and (tags[a] != "skin" and (r[a] != r[b] or r[a] < 4)):
            continue
        sort = "+".join(sorted([tags[a], tags[b]]))
        count[sort] += 1
    return dict(count), pairs


def readback(folder, frames, levels, detail=False):
    begin = time.monotonic()
    body, rig = open_file(folder)
    result = {}
    for level in levels:
        body.modifiers["Sculpt detail"].levels = level
        v, t, r = evaluated(1)
        if body.modifiers["Sculpt detail"].levels != level:
            raise ValueError("Missing level")
        use = (v[t, 1].mean(1) > 1450) & (v[t, 2].mean(1) > 14)
        face = t[use]
        group = r[use]
        tags = codes(group)
        results = {}
        for frame in frames:
            p = evaluated(frame, False)
            contacts, pairs = components(p, face, group)
            print(level, frame, contacts, flush=True)
            record = dict(contacts=contacts)
            if detail:
                for k in sorted(contacts):
                    select = np.array(
                        ["+".join(sorted([tags[a], tags[b]])) == k for a, b in pairs]
                    )
                    xy = v[face[pairs[select]]].mean(axis=(1, 2))
                    extent = np.percentile(xy, [0, 100], axis=0).round(2)
                    print(k, extent.ravel(), flush=True)
                    record[k] = extent.tolist()
            results[str(frame)] = record
        result[str(level)] = results
    write(
        folder / "internal.json",
        dict(
            source=digest(folder / SUBJECT.blend),
            levels=result,
            seconds=round(time.monotonic() - begin, 3),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument(
        "--frames",
        nargs="+",
        type=int,
        default=[1, 15, 16, 17, 18, 19, 43, 76, 97, 145],
    )
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2])
    cli.add_argument("--detail", action="store_true")
    args = cli.parse_args()
    readback(HOME / args.label, args.frames, args.levels, args.detail)
