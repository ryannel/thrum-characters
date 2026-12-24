"""Evaluate contacts on every frame of the reopened deformation, including internal parts."""

from target import SUBJECT, HOME, digest, write
from inspect_master import evaluated, open_file
from interior import components
from quality import strains
from reach import END
import numpy as np
import argparse
import time


def sweep(out, level=1, step=1):
    t0 = time.monotonic()
    body, rig = open_file(out)
    mod = body.modifiers["Sculpt detail"]
    if not 0 <= level <= mod.total_levels or step <= 0:
        raise ValueError("Check detail level and frame interval")
    mod.levels = level
    base, tri, r = evaluated(1)
    f = tri[r == 0]
    records = []
    for frame in range(1, END + 1, step):
        v = evaluated(frame, False)
        if v.shape != base.shape or not np.isfinite(v).all():
            raise ValueError("Unstable geometry")
        count, pairs = components(v, tri, r)
        low, high = strains(base, v, f)
        record = dict(
            frame=frame,
            contacts=count,
            minimum=round(float(low.min()), 6),
            maximum=round(float(high.max()), 6),
            narrow=int((low < 0.44).sum()),
            stretch=int((high > 1.65).sum()),
        )
        if count:
            view = base[tri[pairs[(r[pairs] == 0).any(1)]]].mean(axis=(1, 2))
            if len(view):
                record["range_mm"] = (
                    np.percentile(view, [0, 100], axis=0).round(1).tolist()
                )
        records.append(record)
        if count or (frame - 1) % 24 == 0:
            print(record, round(time.monotonic() - t0, 1), flush=True)
    elapsed = round(time.monotonic() - t0, 2)
    write(
        out / ("sweep" + str(level) + ".json"),
        dict(
            source=digest(out / SUBJECT.blend),
            frames=records,
            level=level,
            step=step,
            seconds=elapsed,
        ),
    )
    print(
        "contact frames",
        sum(bool(r["contacts"]) for r in records),
        "of",
        len(records),
        "elapsed",
        elapsed,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--step", type=int, default=1)
    opts = cli.parse_args()
    sweep(HOME / opts.label, opts.level, opts.step)
