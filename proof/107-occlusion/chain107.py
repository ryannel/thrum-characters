"""Pose and scale individual rigid crowns in the bind pose, then recheck the bite."""

from time import monotonic
import argparse
import numpy as np
from data107 import valid, write, source, digest, OUT
from fit107 import assess, shape, contacts
from evidence107 import evidence
from harness.visible_arch import Exposure, fit
from harness.crown_chain import Chain


def solve(
    f, model, t, lab, mode, lens, *, skip=None, regular=0.015, stride=2, iters=20
):
    views = {
        k: Exposure.from_rays(
            f.project(lens, k), evidence(f.images[k], mode), stride=stride
        )
        for k in f.order
        if k != skip
    }
    x, fitlog = fit(model, t, lab, views, iters=iters, regular=regular)
    stats = assess(f, x, t, lab, mode, lens)
    detail = shape(model.v, x, t, lab)
    mean = {
        k: float(np.mean([r[k] for r in stats.values()]))
        for k in ["coverage", "agreement", "loss"]
    }
    if mode == "known":
        near = np.unique(t[(abs(lab) <= 4) & (lab != 0)])
        detail["error"] = np.quantile(
            np.linalg.norm(x - f.arch("contour3")[0], axis=1)[near], [0.5, 0.9, 1.0]
        ).tolist()
    if not skip:
        detail["contacts"] = contacts(
            f.poses["slip3"] if mode == "photo" else f.poses["contour3"], x
        )
    report = dict(
        mode=mode,
        kind=model.mode,
        cap=model.cap,
        omitted=skip,
        lens=lens,
        mean=mean,
        shape=detail,
        stats=stats,
        fit=fitlog,
    )
    return x, report


def plan(f, study):
    if study == "initial":
        for mode, lens in [("photo", "cam_inspect1c7"), ("known", "individual")]:
            for prior in ("contour3", "rimclean1"):
                for kind, cap in [
                    ("turn", 0.14),
                    ("scale", 0.14),
                    ("lift", 0.14),
                    ("lift", 0.08),
                    ("lift", 0.22),
                ]:
                    yield mode, lens, prior, kind, cap, None
    elif study == "omit":
        for mode, lens in [
            ("photo", "cam_inspect1c7"),
            ("known", "individual"),
            ("photo", "cam_inspect1c1"),
        ]:
            for prior in ("contour3", "rimclean1"):
                for kind in ("turn", "lift"):
                    for k in f.order:
                        yield mode, lens, prior, kind, 0.14, k
    else:
        raise ValueError("Check study")


def run(
    tag,
    source_name="fields1",
    study="initial",
    unprotected=False,
    stride=2,
    regular=0.015,
    iters=20,
):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    f = source(source_name)
    results, poses = {}, {}
    for mode, lens, prior, kind, cap, skip in plan(f, study):
        v, t, lab = f.arch(prior)
        offset = (
            [-2.0, 2.0, -3.0]
            if mode == "known" and prior == "contour3"
            else [0.0, 0.0, 0.0]
        )
        model = Chain(v + offset, t, lab, mode=kind, cap=cap, spacing=not unprotected)
        x, r = solve(
            f,
            model,
            t,
            lab,
            mode,
            lens,
            skip=skip,
            regular=regular,
            stride=stride,
            iters=iters,
        )
        k = "_".join((prior, lens, kind, str(round(cap * 100)), skip or "all"))
        info = r["stats"][skip] if skip else r["mean"]
        g = r["shape"]
        print(
            k,
            round(info["agreement"], 3),
            round(info["loss"], 3),
            round(g["form"]["by_rank"][2]["depth"], 2),
            [a.get("upper/upper", 0) for a in g.get("contacts", {}).values()],
            np.round(g.get("error", []), 2).tolist(),
            round(monotonic() - start, 2),
            flush=True,
        )
        poses[k] = x
        results[k] = dict(**r, mesh=prior, offset=offset)
    np.savez_compressed(out / "fits.npz", **poses)
    seconds = round(monotonic() - start, 2)
    write(
        out / "fits.json",
        dict(
            source=source_name,
            inputs=f.meta["seal"],
            variant=study,
            results=results,
            settings=dict(
                spacing=not unprotected, iters=iters, stride=stride, regular=regular
            ),
            file=digest(out / "fits.npz"),
            seconds=seconds,
        ),
    )
    print(tag, seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source-name", default="fields1")
    cli.add_argument("--study", default="initial")
    cli.add_argument("--unprotected", action="store_true")
    cli.add_argument("--stride", type=int, default=2)
    cli.add_argument("--regular", type=float, default=0.015)
    cli.add_argument("--iters", type=int, default=20)
    run(**vars(cli.parse_args()))
