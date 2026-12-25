"""Refit without each view and vary label sequences on identical training rays."""

import argparse
from time import monotonic
import numpy as np
from data107 import valid, write, source, digest, OUT
from fit107 import case


def plan(f, study):
    if study == "omit":
        for mode, lens in [
            ("known", "individual"),
            ("known", "cam_inspect1c7"),
            ("photo", "cam_inspect1c1"),
            ("photo", "cam_inspect1c7"),
            ("photo", "recorded"),
        ]:
            for prior in ("rimclean1", "contour3"):
                for kind in ("rigid", "arch"):
                    for k in f.order:
                        opts = dict(views=[s for s in f.order if s != k])
                        if mode == "known" and prior == "contour3":
                            opts["offset"] = [-2.0, 2.0, -3.0]
                        yield k, (prior, mode, lens, kind), opts
    elif study == "labels":
        for mode, lens in [
            ("known", "individual"),
            ("known", "cam_inspect1c7"),
            ("photo", "cam_inspect1c1"),
            ("photo", "cam_inspect1c7"),
            ("photo", "individual"),
        ]:
            for prior in ("rimclean1", "contour3"):
                for k in ("left", "right"):
                    for j in [0, -1, 1]:
                        yield k, (prior, mode, lens, "arch"), dict(challenge=k, shift=j)
    elif study == "material":
        for mode, lens in [
            ("photo", "cam_inspect1c7"),
            ("raw", "cam_inspect1c7"),
            ("known", "individual"),
        ]:
            for prior in ("rimclean1", "contour3"):
                for i, e in [
                    (1.0, 1.0),
                    (0.0, 1.0),
                    (1.0, 0.0),
                    (0.25, 0.25),
                    (1.0, 0.25),
                ]:
                    opts = dict(identity=i, exclusion=e)
                    if mode == "known" and prior == "contour3":
                        opts["offset"] = [-2.0, 2.0, -3.0]
                    yield "all", (prior, mode, lens, "arch"), opts
    else:
        raise ValueError("Check challenge")


def run(tag, study, source_name="fields1", iters=16, stride=2):
    out = OUT / valid(tag)
    out.mkdir()
    t0 = monotonic()
    f = source(source_name)
    results, poses = {}, {}
    for n, (k, args, opts) in enumerate(plan(f, study)):
        x, r = case(f, *args, **opts, iters=iters, stride=stride)
        rid = f"run{n:03}"
        tr = r["fit"]
        penalty = tr["history"][tr["best"]]["mean"]
        results[rid] = dict(**r, key=k, criterion=penalty)
        poses[rid] = x
        val = r["stats"][k] if k in r["stats"] else r["mean"]
        print(
            rid,
            *args,
            k,
            opts.get("shift", ""),
            round(penalty, 3),
            round(val["agreement"], 3),
            round(val["loss"], 3),
            round(monotonic() - t0, 2),
            flush=True,
        )
    np.savez_compressed(out / "fits.npz", **poses)
    seconds = round(monotonic() - t0, 2)
    write(
        out / "fits.json",
        dict(
            source=source_name,
            inputs=f.meta["seal"],
            variant=study,
            results=results,
            file=digest(out / "fits.npz"),
            seconds=seconds,
        ),
    )
    print(tag, seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("study", choices=["omit", "labels", "material"])
    cli.add_argument("--source-name", default="fields1")
    cli.add_argument("--iters", type=int, default=16)
    cli.add_argument("--stride", type=int, default=2)
    run(**vars(cli.parse_args()))
