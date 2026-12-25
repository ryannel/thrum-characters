"""Apply unchanged observation tests to the other two development actors."""

import argparse
from time import monotonic
from collections import Counter
import numpy as np
from source105 import Plane, IMG, read, valid, write, OUT, probe
from glare105 import grid, tile, evidence, checksum
from cache100 import verify, proof

ACTORS = ("fixturea", "fixtureb")


def eyes(actor):
    if actor not in ACTORS:
        raise ValueError("Check development split")
    src = IMG / (actor + "dev1") / "input.json"
    cfg = read(src)
    if cfg["actor"] != actor:
        raise ValueError("Check case")
    for view, c in cfg["records"].items():
        rec = c["series"]
        for act in ["neutral", *rec]:
            neutral = act == "neutral"
            v = rec["smile" if neutral else act]
            key, sha, warp = (
                (v["ref"], v["parent"], np.eye(2, 3))
                if neutral
                else (v["key"], v["sha"], np.array(v["warp"]))
            )
            if verify(key)["sha"] != sha:
                raise ValueError("Check photo")
            rgb = np.asarray(proof(key))
            for side, mark in [("R", 468), ("L", 473)]:
                handle = "_".join((act, view, side))
                meta = dict(
                    registered=checksum(src),
                    input=sha,
                    name=key,
                    pitch=v["pitch"],
                    action=act,
                    view=view,
                    side=side,
                )
                if not neutral and v["rejected"]:
                    yield handle, meta, None, v["rejected"]
                    continue
                pl = Plane(np.array(v["neutral"][mark]), v["pitch"], (276, 184), 0.101)
                image = pl.photo(rgb, warp)
                observed = probe(image, pl.step)
                yield handle, meta, (image, observed, pl), None


def run(tag):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    rows = {}
    for actor in ACTORS:
        records = {}
        items = []
        for handle, data, inputs, reason in eyes(actor):
            if reason:
                records[handle] = dict(
                    data, reason=reason, result=dict(status="registration")
                )
                continue
            rgb, obs, pl = inputs
            z = evidence(rgb, pl.step, obs)
            records[handle] = dict(data, result=z.record, obs=obs)
            items.append(tile(rgb, obs, z, pl.step, handle))
        grid(items, count=4).save(out / (actor + ".jpg"), quality=97, subsampling=0)
        counts = dict(Counter(r["result"]["status"] for r in records.values()))
        print(actor, counts, flush=True)
        rows[actor] = dict(images=records, counts=counts)
    write(out / "audit.json", dict(cast=rows, seconds=round(monotonic() - tick, 2)))
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(**vars(cli.parse_args()))
