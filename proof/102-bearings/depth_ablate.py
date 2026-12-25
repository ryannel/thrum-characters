"""Close one information channel at a time while the query pixels stay fixed."""

import argparse
from dataclasses import replace
from time import monotonic
import numpy as np
from correspond import BASE, ORDER, checksum, write, valid, read
from inspection.ray_support import trace
from depth_check import stats
from depth_inputs import read_split, mesh_split, estimated
from outline_run import calibration


def compare(source, out, k, banks, cal, tag, pivot, summary):
    name = tag + "_" + k + ".npz"
    item = source / name
    if checksum(item) != summary[tag]["scores"][k]["record"]:
        raise ValueError("Check archived truth")
    with np.load(item) as f:
        ids, pixels, base, truth, keep, picked = (
            f[m] for m in ("ids", "pixels", "confirmed", "truth", "valid", "depth")
        )

    def pooled(frame):
        return replace(frame, ids=np.where(frame.ids != 0, 1, 0))

    merged = {a: pooled(fr) for a, fr in banks.items()}
    co = trace(k, merged, cal, pivot)
    t = trace(k, banks, cal, pivot)
    if not (
        np.array_equal(ids, t.labels)
        and np.array_equal(pixels, t.pixels)
        and np.array_equal(pixels, co.pixels)
        and np.allclose(t.choose().depth, picked, equal_nan=True)
    ):
        raise ValueError("Changed grid or evidence")
    readings = dict(
        material=co.geometric(identities=False),
        ordinal=t.geometric(),
        normals=co.choose().depth,
        both=picked,
    )
    valid = np.logical_and.reduce([base, *[np.isfinite(x) for x in readings.values()]])
    path = out / name
    np.savez_compressed(
        path, base=base, common=valid, truth=truth, local=t.local, **readings
    )
    result = {}
    for mode, x in readings.items():
        good = base & np.isfinite(x)
        delta = abs(x - truth)
        result[mode] = dict(
            support=stats(delta[good]),
            shared=stats(delta[valid]),
            within=int((delta[good] <= 1.0).sum()),
            beyond=int((delta[good] > 2.0).sum()),
        )
    result.update(
        eligible=int(base.sum()), shared=int(valid.sum()), record=checksum(path)
    )
    print(
        tag,
        k,
        result["shared"],
        [
            round(result[m]["shared"]["p90"], 3) if result["shared"] else None
            for m in readings
        ],
        flush=True,
    )
    return result


def run(tag, source="depth2"):
    t = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    folder = BASE / valid(source)
    doc = read(folder / "depth.json")
    hold, *_ = read_split()
    cal = calibration("origin2")[1]["individual"]
    mesh, pivot, _, sha = mesh_split(hold, cal)
    if sha != doc["asset"]:
        raise ValueError("Changed master")
    results = {}
    for mode in ("exact", "grin", "opposite", "close"):
        views = mesh if mode == "exact" else estimated(mesh, cal, sha, mode)[0]
        results[mode] = {
            k: compare(folder, out, k, views, cal, mode, pivot, doc["known"])
            for k in ORDER
        }
    seconds = round(monotonic() - t, 3)
    write(
        out / "audit.json",
        dict(source=checksum(folder / "depth.json"), scores=results, seconds=seconds),
    )
    print(tag, seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="depth2")
    run(**vars(cli.parse_args()))
