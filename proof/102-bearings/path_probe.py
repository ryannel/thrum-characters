"""Trace an isolated control across the actual jaw and lip surfaces over rig revisions."""

import argparse
from time import monotonic
import numpy as np
from target import read, write, HOME, SUBJECT
from perform import setup, change
from inspect_master import evaluated
from inspection.contacts import Contacts
from inspection.arch_contacts import Attachments
from correspond import BASE, valid, checksum
from slide100 import SLIDE


def surface(keys):
    v, t, r = evaluated(1)
    c = np.mean(v[np.unique(t[r == 4])], axis=0)
    # Retain all dental surfaces, the whole tongue and the surrounding cheek.
    near = np.all(abs(v - c) < [68, 72, 77], axis=1)
    use = (r >= 4) | ((r == 0) & near[t].any(1))
    ix, tri = np.unique(t[use], return_inverse=True)
    tri = tri.reshape(-1, 3)
    part = r[use]
    base = change(keys, {})[ix]
    moving = change(keys, {"jawOpen": 1.0})[ix]
    arch = Attachments.from_open(base, tri, part, moving)
    return ix, tri, part, arch


def probe(master, controls, steps, level):
    src = HOME / valid(master)
    sha = checksum(src / SUBJECT.blend)
    if sha != read(src / "master.json")["sha256"]:
        raise ValueError("Check editor file")
    keys, _, _, _, _ = setup(src, level)
    ix, tri, part, arch = surface(keys)
    v = change(keys, {})[ix].astype(float)
    frames = {}
    with Contacts(v, tri) as tree:
        for ctrl in controls:
            if ctrl not in keys:
                raise ValueError("Unknown control")
            rows = []
            for x in sorted(
                set(
                    np.linspace(0.0, 1.0, steps + 1).round(7).tolist()
                    + [0.455, 0.54, 0.81]
                )
            ):
                p = change(keys, {ctrl: x})[ix].astype(float)
                pairs = tree.pairs(p)
                keep = pairs[arch.keep(pairs)]
                hit = arch.groups(keep)
                correction = float(keys[SLIDE].value) if SLIDE in keys else None
                row = dict(t=x, path=correction, hit=hit)
                if len(keep):
                    row.update(
                        indices=keep.tolist(),
                        centers=p[tri[keep]].mean(axis=2).round(5).tolist(),
                    )
                rows.append(row)
            frames[ctrl] = rows
            errs = [r for r in rows if r["hit"]]
            distinct = sorted({k for r in errs for k in r["hit"]})
            print(
                master,
                ctrl,
                len(rows),
                len(errs),
                [r["t"] for r in errs][:18],
                distinct[:12],
                flush=True,
            )
    return dict(asset=sha, frames=frames)


def run(
    tag, masters, steps=50, level=0, controls=("jawForward", "mouthFunnel"), gate=False
):
    begin = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    if steps < 5 or steps > 500 or len(set(masters)) != len(masters):
        raise ValueError("Check path and step count")
    rows = {}
    failed = []
    for master in masters:
        rec = probe(master, controls, steps, level)
        write(out / (master + ".json"), rec)
        rows[master] = checksum(out / (master + ".json"))
        failed.extend(
            [
                (master, k, row["t"])
                for k, states in rec["frames"].items()
                for row in states
                if row["hit"]
            ]
        )
    seconds = round(monotonic() - begin, 3)
    write(
        out / "audit.json",
        dict(level=level, steps=steps, records=rows, failures=failed, seconds=seconds),
    )
    print(tag, len(failed), seconds)
    if gate and failed:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("masters", nargs="+")
    cli.add_argument("--steps", type=int, default=50)
    cli.add_argument("--level", type=int, default=0)
    cli.add_argument("--controls", nargs="+", default=["jawForward", "mouthFunnel"])
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
