"""Cache same-view development matches for rigid head motion checks."""

import numpy as np
from time import monotonic
import argparse
from PIL import Image
from correspond import (
    load,
    runpair,
    release,
    CONFIG,
    ASSETS,
    unreflect,
    pack,
    verify,
    valid,
    photo,
    read,
    write,
    checksum,
    ROOT,
)
from inspection.dense_match import Field, tracks

CAST = ("fixturea", "fixtureb")
OUT = ROOT / ".cache/review105"
CAMS = ROOT / ".cache/review101"


def inputs(actor):
    if actor not in CAST:
        raise ValueError("Check actor")
    path = CAMS / (actor + "dev1") / "input.json"
    cfg = read(path)
    if cfg["actor"] != actor:
        raise ValueError("Incorrect camera record")
    return cfg, checksum(path)


def receipt(key, folder, values, flip):
    src = [verify(v) for v in values]
    if len(set(v["sha"] for v in src)) != 2:
        raise ValueError("Repeated input")
    tag = key + ("_flip" if flip else "")
    target = folder / (tag + ".npz")
    params = dict(
        sources=values, pins=[v["sha"] for v in src], mode="base", stride=4, flip=flip
    )
    return params, target


def check(target, params):
    meta = read(target.with_suffix(".json"))
    if (
        meta["inputs"] != params
        or meta["file"] != checksum(target)
        or meta["environment"]["models"] != ASSETS
        or meta["environment"]["setting"] != params["mode"]
    ):
        raise ValueError("Stale matches")
    return meta


def measure(folder, key, values):
    a, b = [np.array(verify(k)["size"]) for k in values]
    passes = []
    for flip in (False, True):
        params, f = receipt(key, folder, values, flip)
        check(f, params)
        with np.load(f) as obj:
            x, y = [Field.load(obj, k) for k in ("AB", "BA")]
            if x.shape != y.shape or x.step != params["stride"] or y.step != x.step:
                raise ValueError("Wrong sampling")
            passes.append(tracks(x, y, a, b))
    return passes


def pairs(actor, cfg):
    for view in ("front", "turn"):
        for act, row in cfg["records"][view]["series"].items():
            if row["rejected"]:
                continue
            yield "_".join((actor, view, act)), [row["ref"], row["key"]]
    yield actor + "_neutral", [
        cfg["records"][k]["series"]["smile"]["ref"] for k in ("front", "turn")
    ]


def run(tag):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir(exist_ok=True)
    model = None
    for actor in CAST:
        cfg, _ = inputs(actor)
        for key, values in pairs(actor, cfg):
            for flip in [False, True]:
                params, f = receipt(key, out, values, flip)
                if f.is_file() or f.with_suffix(".json").exists():
                    check(f, params)
                    continue
                if model is None:
                    model, env = load(CONFIG, "base")
                    print(
                        "Loaded",
                        env["device"],
                        round(monotonic() - start, 2),
                        flush=True,
                    )
                t0 = monotonic()
                with Image.open(photo(values[0])) as im, Image.open(
                    photo(values[1])
                ) as jp:
                    data = [z.convert("RGB") for z in (im, jp)]
                    if flip:
                        data = [
                            z.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for z in data
                        ]
                    data = runpair(model, *data)
                    saved = pack(unreflect(data) if flip else data, params["stride"])
                    with f.open("xb") as z:
                        np.savez(z, **saved)
                write(
                    f.with_suffix(".json"),
                    dict(
                        inputs=params,
                        environment=env,
                        file=checksum(f),
                        seconds=round(monotonic() - t0, 3),
                    ),
                )
                print(f.stem, round(monotonic() - t0, 3), flush=True)
                del data, saved
    if model is not None:
        del model
        release()
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(**vars(cli.parse_args()))
