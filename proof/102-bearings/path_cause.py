"""Intervene on one layer at a time in memory. Compare the same moving controls."""

import argparse
from time import monotonic
import numpy as np
from correspond import BASE, valid, write, checksum
from target import read, HOME, SUBJECT
from perform import setup, change
from inspect_master import bpy
from path_probe import surface
from inspection.contacts import Contacts
from slide100 import SLIDE


def run(tag, master):
    tick = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    src = HOME / valid(master)
    sha = checksum(src / SUBJECT.blend)
    if sha != read(src / "master.json")["sha256"]:
        raise ValueError("Check file")
    keys, _, _, _, _ = setup(src, 0)
    ix, t, parts, arch = surface(keys)
    v = change(keys, {})[ix]
    layers = {
        "dental": bpy.data.objects["Teeth"].data.shape_keys.key_blocks[
            "Fitted crowns and gums"
        ],
        "contour": keys["Corrective contour rest"],
    }
    if any(k.value != 1.0 for k in layers.values()):
        raise ValueError("Need both identity layers")
    results = {}
    with Contacts(v, t) as tree:
        for ctrl, (a, b) in [
            ("jawForward", (0.38, 0.60)),
            ("mouthFunnel", (0.74, 1.0)),
        ]:
            rows = []
            for x in np.linspace(a, b, round((b - a) * 50) + 1):
                state = {ctrl: float(x)}
                row = {"t": float(x)}
                poses = {}
                for which in ("both", *layers):
                    for key, obj in layers.items():
                        obj.value = float(key != which)
                    p = change(keys, state)[ix].copy()
                    hit = arch.groups(tree.pairs(p))
                    poses[which] = p
                    row[which] = dict(contacts=hit, glide=float(keys[SLIDE].value))
                for which in layers:
                    delta = poses["both"] - poses[which]
                    row[which]["maximum_change_mm"] = {
                        k: float(np.linalg.norm(delta[np.unique(t[use])], axis=1).max())
                        for k, use in [
                            ("skin", parts == 0),
                            ("teeth", parts == 4),
                            ("tongue", parts == 5),
                        ]
                    }
                    if abs(row[which]["glide"] - row["both"]["glide"]) > 1e-6:
                        raise ValueError("Different jaw driver")
                rows.append(row)
            results[ctrl] = rows
            print(
                ctrl,
                len(rows),
                {
                    k: sum(bool(r[k]["contacts"]) for r in rows)
                    for k in ("both", *layers)
                },
                flush=True,
            )
    for k in layers.values():
        k.value = 1.0
    if checksum(src / SUBJECT.blend) != sha:
        raise ValueError("Source changed")
    write(
        out / "audit.json",
        dict(
            asset=sha,
            master=master,
            omitted={k: v.name for k, v in layers.items()},
            controls=results,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("master")
    run(**vars(cli.parse_args()))
