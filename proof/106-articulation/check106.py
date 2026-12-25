"""Audit decoded motion, including short sweeps across every pair of samples."""

import argparse
from time import monotonic
import numpy as np
from export106 import (
    inputs,
    OUT,
    read,
    write,
    digest,
    valid,
    Attachments,
    Contacts,
    MATERIALS,
)


def load(tag, reader):
    if reader not in ("blender", "three"):
        raise ValueError("Check reader")
    path = OUT / valid(tag)
    doc = read(path / "export.json")
    report = read(path / (reader + ".json"))
    a = path / (reader + ".raw")
    b = path / (reader + ".tri")
    if (
        doc["take"] != digest(OUT / valid(doc["source"]) / "samples.json")
        or doc["clip"] != digest(path / "portrait.glb")
        or report["clip"] != doc["clip"]
        or report["manifest"] != digest(path / "export.json")
        or report["reader"] != reader
        or report["samples"] != digest(a)
        or report["triangles"] != digest(b)
        or not 0 <= report["seam"] < 0.0001
    ):
        raise ValueError("Invalid decode provenance or mismatched material seams")
    recipe, m, x = inputs(doc["source"])
    tr = np.fromfile(b, dtype="i").reshape(-1, 3)
    # The two decoders dump the actual triangle indices through their imported
    # per-site attribute in manifest order. Disallow missing or flipped faces.
    expected = np.concatenate(
        [m["tri"][m["part"] == MATERIALS.index(k)] for k in doc["parts"]]
    )
    if not np.array_equal(tr, expected):
        raise ValueError("Unexpected topology")
    if a.stat().st_size != x.size * 4:
        raise ValueError("Bad decoded length")
    y = np.memmap(a, dtype="f", mode="r", shape=x.shape)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite motion")
    return doc, recipe, m, x, y


def run(tag, reader, gate=False):
    tick = monotonic()
    path = OUT / valid(tag)
    doc, recipe, m, x, y = load(tag, reader)
    keyed = np.zeros(len(y), bool)
    keyed[doc["keys"]] = True
    error = np.linalg.norm(y - x, axis=-1)

    def summary(ids):
        row = error[:, ids]
        i, j = np.unravel_index(row.argmax(), row.shape)
        return dict(
            peak=float(row[i, j]),
            keyed=float(row[keyed].max()),
            rms=float(np.mean(row**2) ** 0.5),
            site=int(ids[j]),
            frame=i / doc["steps"],
            action=recipe["frames"][i]["action"],
            over_04=int(np.sum(row.max(1) > 0.0401)),
            over_10=int(np.sum(row.max(1) > 0.1)),
        )

    stats = {
        k: summary(np.unique(m["tri"][m["part"] == i])) for i, k in enumerate(MATERIALS)
    }
    total = summary(np.arange(len(m["neutral"])))
    print(tag, reader, total, flush=True)
    bad = []
    arch = Attachments(m["side"], m["slot"], m["part"])
    with Contacts(m["neutral"], m["tri"]) as tree:
        for i, b in enumerate(y):
            for a in ((i - 1, i) if i else (0,)):
                pairs = tree.pairs(y[a], b)
                kept = pairs[arch.keep(pairs)]
                if not len(kept):
                    continue
                event = dict(
                    lo=a / doc["steps"],
                    hi=i / doc["steps"],
                    n=len(kept),
                    groups=arch.groups(kept),
                    triangles=kept[:128].tolist(),
                    parents=m["parents"][kept[:128]].tolist(),
                )
                if a != i and len(kept) <= 512:
                    from trajectory106 import localize

                    loc = localize(y[a].astype(float), b.astype(float), m["tri"], kept)
                    loc.pop("separating_axis")
                    event["probe"] = loc
                bad.append(event)
                print(
                    tag,
                    reader,
                    event["lo"],
                    event["hi"],
                    event["n"],
                    event["groups"],
                    flush=True,
                )
    ok = (
        not bad
        and total["keyed"] <= 0.002
        and total["peak"] <= doc["tolerance"] + 0.0001
    )
    result = dict(
        decoded=digest(path / (reader + ".json")),
        measurements=stats,
        errors=total,
        samples=len(y),
        sweeps=len(y) - 1,
        failed=bad,
        passed=ok,
        seconds=round(monotonic() - tick, 2),
    )
    write(path / (reader + "_check.json"), result)
    print(tag, reader, ok, len(bad), round(total["peak"], 6), result["seconds"])
    if gate and not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("reader", choices=["three", "blender"])
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
