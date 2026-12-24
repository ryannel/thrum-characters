"""Adapt the oral wall to a single paired rest arch. Exercise the original controls."""

from time import monotonic
import argparse
import numpy as np
from target import read, write, HOME, digest
from cache100 import valid
from harness.oral_pressure import settle, Lining
from harness.arch_form import ArchFit
from conform import islands
from arch100 import rigid
from occlusion100 import cached, conflicts
from jaw_section import chart


def study(source, arch):
    d = cached(source, 0)
    record = read(HOME / valid(arch) / "arch.json")
    if record["sha"] != str(d["sha"]):
        raise ValueError("Check anatomy")
    fit = ArchFit(**record["fit"])
    recipes = read(HOME / str(d["source"]) / "recipes.json")
    raw = np.load(HOME / recipes["options"]["src"] / "basis.npz")
    q, _, tag = islands()
    if not np.array_equal(q, raw["q"]):
        raise ValueError("Check source")
    return d, fit, raw["v"], Lining(raw["v"], q, tag == 1)


def sample(d, base, candidate, states):
    arch = np.r_[d["high"], d["low"]]
    ix = d["ix"]
    face = ix < len(base)
    models = []
    for key in states:
        i = list(d["names"]).index(key)
        v = base.copy()
        v[ix[face]] = d["p"][i, face]
        models.append((v, d["p"][i, arch].astype(float), candidate[i, arch]))
    return models


def evaluate(d, v, x):
    face = d["ix"] < len(x)
    u = v.copy()
    u[:, face] += x[d["ix"][face]]
    selected = [k for k in d["names"] if not k.startswith("Detail ")]
    return u, conflicts(d, u, selected=selected)


def run(label, source, arch, states, steps, margin, minimum, stiffness, trace):
    start = monotonic()
    out = HOME / valid(label)
    args = locals().copy()
    args.pop("out")
    args.pop("start")
    d, fit, base, lining = study(source, arch)
    v = rigid(d, fit)
    models = sample(d, base, v, states)
    x = settle(
        lining,
        models,
        steps=steps,
        margin=margin,
        minimum=minimum,
        stiffness=stiffness,
        trace=trace,
    )
    print("solved", round(monotonic() - start, 2), flush=True)
    u, bad = evaluate(d, v, x)
    out.mkdir(exist_ok=True, parents=True)
    np.save(out / "wall.npy", x)
    report = dict(
        cfg=args,
        fit=read(HOME / arch / "arch.json")["fit"],
        wall=digest(out / "wall.npy"),
        master=str(d["source"]),
        sha=str(d["sha"]),
        contacts=bad,
        seconds=round(monotonic() - start, 3),
    )
    write(out / "trial.json", report)
    chart(d, [d["p"], u], ["rest", "pose_smile", "pose_aa"], out / "section.jpg")
    print(
        "failed",
        len(bad),
        {k: v for k, v in bad.items() if k in states},
        list(bad)[:8],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", default="sockets1")
    cli.add_argument("--arch", default="arch1")
    cli.add_argument("--label", required=True)
    cli.add_argument(
        "--states",
        nargs="+",
        default=["rest", "jaw", "pose_smile", "pose_oo", "jawForward"],
    )
    cli.add_argument("--steps", type=int, default=5)
    cli.add_argument("--margin", type=float, default=0.43)
    cli.add_argument("--minimum", type=float, default=1.5)
    cli.add_argument("--stiffness", type=float, default=42.0)
    cli.add_argument("--trace", action="store_true")
    run(**vars(cli.parse_args()))
