"""Run a fixed set of ablations against the instrument on a known face."""

import argparse
from time import monotonic
import numpy as np
from trial104 import load, run as trial, OUT, write, valid, checksum

CASES = {
    "rigid": dict(points=0),
    "outline": dict(points=32, depth=0.0, direction=0.0),
    "slope": dict(points=32, depth=0.0),
    "depth": dict(points=32, direction=0.0, depth=1.0),
    "both": dict(points=32),
    "firm": dict(points=32, spread=1.6),
    "local": dict(points=57, sigma=24.0),
    "broad": dict(points=22, sigma=37.0),
}


def summary(book):
    values = book["series"][-1]
    obs = book["observations"][-1]
    err = {}
    for measure in ("face", "teeth", "pupil", "chin"):
        per = [r[measure][1] for r in values.values()]
        err[measure] = dict(average=float(np.mean(per)), peak=max(per))
    return dict(
        **err,
        gradient=obs["gradient"],
        angle=max(r["angle"] for r in values.values()),
        volume=obs["volume"],
        contour=float(np.mean([r["contour"] for r in obs["views"].values()])),
        seconds=book["seconds"]
    )


def run(tag, recipe=None, initial="recorded", indices=(0, 1, 2), mode="instrument"):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    session = load(mode, 432)
    records = {}
    for name in recipe or CASES:
        settings = dict(sigma=32.0, spread=3.0, iters=18)
        settings.update(CASES[name])
        data = {}
        for index in indices:
            key = valid(tag + "_" + name + str(index))
            book = trial(
                key,
                mode,
                distortion=index,
                initial=initial,
                replay=session,
                render=False,
                **settings
            )
            row = summary(book)
            data[str(index)] = dict(
                trial=key, sha=checksum(OUT / key / "neutral.json"), **row
            )
            print(
                "condition",
                name,
                index,
                round(row["teeth"]["peak"], 2),
                round(row["contour"], 2),
                flush=True,
            )
        records[name] = data
        write(out / (valid(name) + ".json"), data)
    write(
        out / "measures.json",
        dict(records=records, seconds=round(monotonic() - start, 2)),
    )
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--recipe", nargs="+", choices=list(CASES))
    cli.add_argument("--indices", type=int, nargs="+", default=[0, 1, 2])
    cli.add_argument("--mode", choices=["exact", "instrument"], default="instrument")
    cli.add_argument("--initial", default="recorded")
    run(**vars(cli.parse_args()))
