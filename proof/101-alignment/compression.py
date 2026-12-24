"""Audit material collapse of a region automatically identified by a prior failed run."""

import argparse
from time import monotonic
import numpy as np
from resolution import Evaluator
from archive101 import CACHE
from target import read, write
from cache100 import valid
from passage import sequence
from gaze_matrix import aim
from inspection.dynamics import stretch
from inspection.records import checksum, signature


def run(master, label, locator, zone, levels, start, end):
    previous = CACHE / valid(locator) / "report.json"
    source = read(previous)
    if source["kind"] != "clearance":
        raise ValueError("Need a failed contact run")
    faces = sorted(
        {
            parent
            for entry in source["meta"]["trace"].values()
            for row in entry.values()
            for case in row["paths"].values()
            for site in case["sites"].values()
            for parent, region in zip(site["parents"], site["regions"], strict=True)
            if parent >= 0 and region == zone
        }
    )
    if not faces:
        raise ValueError("No previous contact in this region")
    dest = CACHE / valid(label)
    dest.mkdir(exist_ok=False)
    tick = monotonic()
    x = Evaluator(master)
    if not all(x.zones[i] == zone for i in faces):
        raise ValueError("Lost material ownership")
    # Match the actor and neutral basis used to identify the original patch.
    basis = checksum(x.base)
    if any(
        c["inputs"]
        not in {
            signature(
                dict(
                    action=k.split("/")[0],
                    basis=basis,
                    levels=source["meta"]["levels"],
                    ablate=v,
                )
            )
            for v in [True, False]
        }
        for k, c in source["cases"].items()
    ):
        raise ValueError("Wrong artist cage or actor")
    script = list(sequence(x.recipe["actions"]))
    if not 0 <= start < end <= len(script):
        raise ValueError("Check frame limits")
    rows = {}
    for level in levels:
        aim(x.rig, {})
        x.select(level)
        sel = np.isin(x.parent, faces)
        if int(sel.sum()) != 2 * len(faces) * 4**level:
            raise ValueError("Incomplete patch")
        block = []
        for i in range(start, end):
            k, extreme, weights = script[i]
            aim(x.rig, weights)
            p, t = x.frame(weights)
            entry = dict(frame=i, action=k, weights=weights)
            for name, tri in [("fixed", x.tri), ("live", t)]:
                data = stretch(x.neutral, p, tri[sel])
                entry[name] = dict(
                    min_ratio=float(data[:, 0].min()),
                    area_min=float(data[:, 2].min()),
                    area_max=float(data[:, 2].max()),
                    median=float(np.median(data[:, 0])),
                    peak=float(data[:, 1].max()),
                    patch=int(x.parent[sel][np.argmin(data[:, 0])]),
                )
            block.append(entry)
        rows[level] = block
        print(
            master,
            zone,
            level,
            *(
                round(min(r[k]["min_ratio"] for r in block), 4)
                for k in ["fixed", "live"]
            ),
            flush=True
        )
    x.close()
    write(
        dest / "compression.json",
        dict(
            master=master,
            file=x.sha,
            locator=checksum(previous),
            zone=zone,
            faces=faces,
            series=rows,
            seconds=round(monotonic() - tick, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("locator")
    cli.add_argument("zone")
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2])
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--end", type=int, default=130)
    run(**vars(cli.parse_args()))
