"""Audit previously applied registration against the raw frame and a camera hypothesis."""

import argparse
from time import monotonic
import numpy as np
from fields105 import CAST, OUT, inputs, read, valid, write, checksum
from inspection.head_motion import choose


def run(tag, aligned="anchors1", raw=("anchors2", "anchors3"), gate=False):
    t0 = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    paths = [OUT / valid(k) / "motion.json" for k in (aligned, *raw)]
    versions = [read(p) for p in paths]
    if (
        versions[0].get("unwarp", False)
        or not all(v["unwarp"] for v in versions[1:])
        or len(set(v["fold"] for v in versions[1:])) != len(raw)
        or len(set(v["cache"] for v in versions)) != 1
    ):
        raise ValueError(
            "Need raw controls with distinct partitions on the same images"
        )
    data = {}
    for actor in CAST:
        cfg, pin = inputs(actor)
        if any(v["cast"][actor]["pair"] != pin for v in versions):
            raise ValueError("Different camera inputs")
        tables = [v["cast"][actor]["cameras"] for v in versions]
        for k, r in tables[0].items():
            key = actor + "_" + k
            a = [v[k] for v in tables[1:]]
            if any(row["status"] != "estimated" for row in [r, *a]):
                data[key] = dict(status="missing", registered=r["status"])
                continue
            if (
                r["test"] != a[0]["test"]
                or versions[0]["fold"] != versions[1]["fold"]
                or versions[0]["mode"] != versions[1]["mode"]
                or r["features"] != a[0]["features"]
            ):
                raise ValueError("Mismatched control samples")
            score = np.array([[z["test"], *z["before"][1], *z["after"][1]] for z in a])
            external = None
            if min(z["features"] for z in a):
                external = [
                    [
                        z["features"],
                        *[x["within"] for x in z["sift"]],
                        *[x["median"] for x in z["sift"]],
                    ]
                    for z in a
                ]
            status = choose(score, witnesses=external)
            before = np.array(r["before"][1])
            delta = before - score[0, 1:3]
            data[key] = dict(
                status=status,
                registered=before.tolist(),
                excess=delta.tolist(),
                older_worse=bool(delta[0] > 0.15 or delta[1] > 0.22),
                held=score.tolist(),
                descriptor=external,
            )
            print(
                key,
                status,
                "landmark error",
                np.round(before, 2).tolist(),
                "extra",
                delta.round(2).tolist(),
            )
    failed = [
        k for k, r in data.items() if r["status"] not in ("stationary", "corrected")
    ]
    write(
        out / "audit.json",
        dict(
            files={p.parent.name: checksum(p) for p in paths},
            cases=data,
            held=failed,
            seconds=round(monotonic() - t0, 2),
        ),
    )
    print(
        tag,
        "landmark regressions",
        sum(r.get("older_worse", False) for r in data.values()),
        "unresolved",
        len(failed),
    )
    if gate and failed:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--aligned", default="anchors1")
    cli.add_argument("--raw", nargs="+", default=["anchors2", "anchors3"])
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
