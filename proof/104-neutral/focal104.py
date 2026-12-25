"""Neutral-only variation of the principal point and pixel focal length."""

from time import monotonic
import argparse
import numpy as np
from trial104 import load, run as trial, OUT, write, valid, checksum
from controls104 import summary


def score(obs):
    """Compare views equally including each channel in its own natural units.
    Screen contour in approximate mm, chord distance in small-angle degrees,
    and median optical range deviation in mm. Never use a dental target."""
    rows = list(obs["views"].values())
    values = {}
    for k in ("contour", "normal", "depth"):
        values[k] = float(np.mean([r[k] for r in rows]))
    values["pupils"] = float(np.mean([x for r in rows for x in r.get("marker", [])]))
    return values


def run(tag, mode, omit=(), distortion=0, initial="recorded", pupil=6.0, width=432):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    session = load(mode, width)
    cases = [(False, None), (True, None), (False, 6500.0)] + [
        (True, v) for v in (3500.0, 4600.0, 5500.0, 6500.0, 8400.0, 11000.0, 15000.0)
    ]
    record = {}
    for i, (centered, focal) in enumerate(cases):
        key = valid(tag + "c" + str(i))
        doc = trial(
            key,
            mode,
            width=width,
            distortion=distortion,
            initial=initial,
            replay=session,
            render=False,
            points=32,
            sigma=32.0,
            spread=3.0,
            iters=18,
            pupil=pupil,
            omit=omit,
            depth=0.0,
            centered=centered,
            focal=focal,
        )
        stats = score(doc["observations"][-1])
        extra = summary(doc) if mode != "photo" else {}
        record[key] = dict(
            eyes=doc["eyes"],
            start=initial,
            centered=centered,
            focal=focal,
            stats=stats,
            control=extra,
            proof=checksum(OUT / key / "neutral.json"),
        )
        print(
            "row",
            key,
            "center",
            int(centered),
            focal,
            np.round(list(stats.values()), 3),
            round(extra.get("teeth", {}).get("peak", -1.0), 2),
            flush=True,
        )
    stats = dict(seconds=round(monotonic() - start, 2), cases=record, mode=mode)
    write(out / "table.json", stats)
    print(tag, stats["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("mode", choices=("photo", "exact", "instrument"))
    cli.add_argument("--initial", default="recorded")
    cli.add_argument("--omit", nargs="+", default=())
    cli.add_argument("--width", type=int, default=432)
    cli.add_argument("--distortion", type=int, default=0)
    run(**vars(cli.parse_args()))
