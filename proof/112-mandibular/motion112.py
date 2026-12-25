"""Audit one fixed mandibular correction in the moving jaw's local coordinates."""

import argparse
from time import monotonic
import numpy as np
from cache100 import valid, write, digest, ROOT
from check106 import load, OUT as CLIPS
from inspection.take_difference import matching, jaw_error

OUT = ROOT / ".cache/review112"


def audit(a, b):
    matching(a[1:3], b[1:3])

    def groups(m):
        lower = m["side"] == 1
        t = m["tri"]
        return np.unique(
            t[lower & np.isin(m["slot"], [18, 19, 21, 22]) & (m["part"] == 4)]
        ), np.unique(t[lower & (m["part"] == 6)])

    ix = groups(a[2])
    if not all(np.array_equal(u, v) for u, v in zip(ix, groups(b[2]), strict=True)):
        raise ValueError("Changed material identifiers")
    return {k: jaw_error(a[i], b[i], *ix) for i, k in ((3, "live"), (4, "decoded"))}


def run(tag, before, after):
    out = OUT / valid(tag)
    out.mkdir()
    t = monotonic()
    report = {}
    for reader in ["blender", "three"]:
        report[reader] = audit(load(before, reader), load(after, reader))
        print(reader, report[reader]["decoded"], flush=True)
    wall = round(monotonic() - t, 2)
    write(
        out / "jaw.json",
        dict(
            clips={k: digest(CLIPS / k / "portrait.glb") for k in (before, after)},
            results=report,
            seconds=wall,
        ),
    )
    print(tag, wall, flush=True)
    if not all(row["ok"] for rows in report.values() for row in rows.values()):
        raise SystemExit("Jaw-local movement or new change outside selected crowns")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("before")
    cli.add_argument("after")
    run(**vars(cli.parse_args()))
