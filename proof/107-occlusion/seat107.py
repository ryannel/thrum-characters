"""Condition a single lower arch translation on entire jaw trajectories."""

import argparse
from dataclasses import replace
from time import monotonic
import numpy as np
from trace107 import load
from bite107 import jaws, check
from data107 import valid, write, source, digest, OUT
from harness.paired_bite import separate
from inspection.contacts import Contacts


def settle(arc, tree, initial, poses, margin):
    before = check(arc, tree, initial, poses)
    issues = {k: r for k, r in before.items() if r["opposite"] or r["same"]}
    q, x, n = separate(arc, tree, initial, poses, margin=margin)
    after = check(arc, tree, q, poses)
    if any(r["opposite"] or r["same"] for r in after.values()):
        raise ValueError("Check closure")
    return q, dict(issues=issues, delta=x.tolist(), cuts=n)


def run(tag, travel="travel6", start="bite3", groups=("lift14",), margin=0.045):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    doc, data = load(start, "jaws")
    rec, m = load(travel, "travel")
    src = source(doc["source"])
    if (
        rec["level"] != 0
        or doc["inputs"] != rec["inputs"]
        or doc["host"] != rec["host"]
        or src.meta["seal"] != rec["inputs"]
    ):
        raise ValueError("Check geometry and cache")
    arc = jaws(src.poses[rec["host"]])[0]
    if not np.array_equal(data["index"], arc.idx) or not np.allclose(
        m["rest"][m["teeth"]], arc.rest, atol=0.00005, rtol=0.0
    ):
        raise ValueError("Check dental mesh")
    arc = replace(arc, idx=np.arange(len(arc.idx)))
    names = rec["names"]
    poses = {
        k: arc.rest + m["d"][i, m["teeth"]]
        for i, k in enumerate(names)
        if k == "rest" or k.startswith(("path/", "control/jaw", "target/"))
    }
    report = {}
    with Contacts(arc.rest, arc.tri) as tree:
        for group in groups:
            key = group + "_settled"
            q, info = settle(arc, tree, data[key], poses, margin)
            data[group + "_travel"] = q
            report[group] = info
            print(
                group,
                len(info["issues"]),
                info["cuts"],
                np.round(info["delta"], 4),
                round(monotonic() - tick, 2),
                flush=True,
            )
    np.savez_compressed(out / "jaws.npz", **data)
    write(
        out / "jaws.json",
        dict(
            doc,
            settle=dict(
                start=start,
                travel=travel,
                margin=margin,
                inputs=[
                    digest(OUT / start / "jaws.json"),
                    digest(OUT / travel / "travel.json"),
                ],
                samples=len(poses),
                results=report,
            ),
            file=digest(out / "jaws.npz"),
            seconds=round(monotonic() - tick, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--travel", default="travel6")
    cli.add_argument("--start", default="bite3")
    cli.add_argument("--groups", nargs="+", default=["lift14"])
    cli.add_argument("--margin", type=float, default=0.045)
    run(**vars(cli.parse_args()))
