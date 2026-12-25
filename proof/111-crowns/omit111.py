"""Remove each bearing's data for the incremental edit before scoring that angle.

The parent itself has already seen these views. This is a sensitivity
experiment for the added deformation, never a blind subject test.
"""

import argparse
from time import monotonic
import numpy as np
from joints111 import OUT, ARCH
from cache100 import digest, read, valid, write
from forms111 import Reference
from search111 import Projection, pool, package, choose


def run(tag, source="ridge3"):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    folder = OUT / valid(source)
    model = read(ARCH / source / "bind.json")["proximal"]
    saved = read(folder / "trial.json")
    if (
        model["trial"] != digest(folder / "trial.json")
        or saved["constraints"] != digest(folder / "constraints.npz")
        or model["omit"] is not None
    ):
        raise ValueError("Check full training run")
    with np.load(folder / "constraints.npz") as z:
        M = z["M"]
        r = z["r"]
    ref = Reference()
    try:
        if ref.m.seal != saved["source"]:
            raise ValueError("Check baseline")
        views = {k: Projection(ref, k) for k in ref.m.views["smile"]}
        trials = pool(ref, views)
        for t, old in zip(trials, saved["trials"], strict=True):
            if (
                t[0] != old["joint"]
                or t[1] != old["options"]
                or not np.array_equal(t[2], old["weights"])
                or any(not np.array_equal(x, old["rays"][k]) for k, x in t[3].items())
            ):
                raise ValueError("Changed trial")
        results = {}
        for omit in [None, *views]:
            keep = np.array([name.split("/")[1] != omit for name in saved["names"]])
            idx, score = choose(
                trials,
                views,
                model["tolerance"],
                omit,
                guard=model["guard"],
                limits=(M[keep], r[keep]),
            )
            if omit is None and idx.tolist() != saved["choices"]:
                raise ValueError("Full solution changed")
            d, rows, diag, stats = package(ref, views, trials, idx)
            check = ref.inspect(d)
            losses = []
            for a, f in check.items():
                losses.extend([[a, *item] for item in (f["deny"] + f["desk"])])
            results[omit or "all"] = dict(
                score=score,
                choices=idx.tolist(),
                held=stats.get(omit),
                measurements=stats,
                quality=diag,
                failures=losses,
                contacts=sum(q["contact"] for q in check.values()),
            )
            print("omit", omit, idx, stats.get(omit), losses, flush=True)
        secs = round(monotonic() - start, 2)
        write(
            out / "omissions.json",
            dict(source=source, receipt=model["trial"], checks=results, seconds=secs),
        )
        print(tag, secs)
    finally:
        ref.m.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="ridge3")
    run(**vars(cli.parse_args()))
