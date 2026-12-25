"""Isolate changes to the fixed upper crowns after both importers."""

import argparse
from time import monotonic
import numpy as np
from cache100 import ROOT, valid, write, digest
from check106 import load, OUT as EXPORT
from inspection.take_difference import matching

OUT = ROOT / ".cache/review111"


def audit(a, b):
    matching(a[1:3], b[1:3])
    ma, mb = a[2], b[2]

    def upper(m):
        return np.unique(m["tri"][(m["side"] == -1) & (m["part"] == 4)])

    ids = upper(ma)
    if not len(ids) or not np.array_equal(ids, upper(mb)):
        raise ValueError("Check upper crown sites")
    rows = {}
    for title, x, y in (("live", a[3], b[3]), ("decoded", a[4], b[4])):
        if x.shape != y.shape or len(x) != len(a[1]["frames"]):
            raise ValueError("Incompatible motion")
        outside = np.ones(len(x[0]), bool)
        outside[ids] = False
        d0 = y[0].astype(float) - x[0]
        v = r = peak = 0.0
        for i in range(0, len(x), 12):
            q = y[i : i + 12].astype(float) - x[i : i + 12]
            v = max(v, float(np.linalg.norm(q[:, outside], axis=-1).max()))
            r = max(r, float(np.linalg.norm(q - d0, axis=-1).max()))
            peak = max(peak, float(np.linalg.norm(q[:, ids], axis=-1).max()))
        changed = int((np.linalg.norm(d0[ids], axis=1) > 0.0005).sum())
        rows[title] = dict(
            samples=len(x),
            changed=changed,
            peak=peak,
            rest_relative=r,
            outside=v,
            passed=changed > 0 and max(v, r) < 0.0005,
        )
    return rows


def compare(tag, before, after):
    t = monotonic()
    path = OUT / valid(tag)
    path.mkdir()
    rows = {}
    for reader in ("three", "blender"):
        rows[reader] = audit(load(before, reader), load(after, reader))
        print(reader, rows[reader], flush=True)
    secs = round(monotonic() - t, 2)
    write(
        path / "rigid.json",
        dict(
            clips={k: digest(EXPORT / k / "portrait.glb") for k in (before, after)},
            rows=rows,
            seconds=secs,
        ),
    )
    print(tag, secs, flush=True)
    if not all(r["passed"] for row in rows.values() for r in row.values()):
        raise SystemExit("Unexpected movement")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("before")
    cli.add_argument("after")
    compare(**vars(cli.parse_args()))
