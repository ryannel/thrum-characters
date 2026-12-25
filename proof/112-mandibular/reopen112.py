"""Confirm the fixed lower sculpture through the real jaw on two reopened files."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image
from origin112 import OUT, valid, write, digest, labels, probe
from poses109 import load, HOME
from target import SUBJECT
from local108 import Model
from separate109 import pose
from proof109 import picture
from evidence107 import patch
from smile104 import panel
from inspection.paired_evidence import compare
from trace107 import masks


def run(tag, before="live4", after="live5"):
    out = OUT / valid(tag)
    out.mkdir()
    t = monotonic()
    report = {}
    models = []
    data = []
    try:
        for k in (before, after):
            rec, db = load(k)
            if rec["level"] != 2 or rec["sha"] != digest(
                HOME / rec["master"] / SUBJECT.blend
            ):
                raise ValueError("Check capture")
            m = Model(rec["src"], rec["travel"])
            models.append(m)
            if m.seal["geometry"] != rec["shape"] or m.seal["motion"] != rec["motion"]:
                raise ValueError("Check candidate")
            data.append((m.geometry("rest")[0], db))
        a, b = models
        if not (
            np.array_equal(a.t, b.t)
            and np.array_equal(a.m["ix"], b.m["ix"])
            and a.seal["motion"] == b.seal["motion"]
        ):
            raise ValueError("Changed material sites")
        teeth = a.m["teeth"]
        ts = labels(a.s)
        earlier, later = [probe(r[teeth], ts) for r, db in data]
        use = np.unique(np.vstack([ts[k] for k in (-2, -1, 1, 2)]))
        index = teeth[use]
        keep = np.ones(len(data[0][0]), bool)
        keep[index] = False
        d0 = data[1][0] - data[0][0]
        if np.max(abs(d0[keep])) > 1.0e-6:
            raise ValueError("Changed another part at rest")
        panels = []
        for action in a.views:
            states = [
                pose(m, db[action], 0, "live")
                for m, (_, db) in zip(models, data, strict=True)
            ]
            R = data[0][1][action]["R"][0]
            d = states[1] - states[0]
            expected = d0[index] @ R
            other = float(np.max(np.linalg.norm(d[keep], axis=1)))
            local = float(np.max(np.linalg.norm(d[index] - expected, axis=1)))
            views = {}
            report[action] = dict(outside=other, local=local, views=views)
            for k, v in a.views[action].items():
                pics, regions = zip(
                    *[
                        picture(m, v, p, -54)
                        for m, p in zip(models, states, strict=True)
                    ],
                    strict=True
                )
                x, y = [z == 3 for z in regions]
                core, likely, possible = [
                    v.z["lower_teeth_" + e] for e in ("core", "likely", "possible")
                ]
                z = compare(x, y, core, likely, possible)
                lost = (x & ~y & likely) | (~x & y & ~likely)
                gained = (~x & y & likely) | (x & ~y & ~likely)
                views[k] = dict(
                    dice=[z.before, z.after],
                    bounds=[z.lower, z.upper],
                    added=int(gained.sum()),
                    lost=int(lost.sum()),
                    supported=bool(
                        core.any()
                        and "lower_teeth" not in v.exclude
                        and "enamel" not in v.exclude
                    ),
                )
                if (action, k) in (
                    ("aa", "front"),
                    ("aa", "low"),
                    ("aa", "right45"),
                    ("smile", "low"),
                    ("bite", "front"),
                    ("ee", "front"),
                ):
                    name = action.upper() + "    /    " + k
                    marked = np.asarray(pics[1]) * 0.54
                    marked[gained] = [66, 235, 202]
                    marked[lost] = [255, 164, 59]
                    iy, ix = np.where(likely | x | y)
                    centre = np.array(
                        [0.5 * (ix.min() + ix.max()), 0.5 * (iy.min() + iy.max())]
                    )
                    notes = [
                        name,
                        "%.1f %%" % (100 * z.before),
                        "%.1f %%" % (100 * z.after),
                        "+%d    /    −%d" % (gained.sum(), lost.sum()),
                    ]
                    panels.append(
                        [
                            (patch(g, centre, (132, 59)), label)
                            for g, label in zip(
                                (
                                    Image.fromarray(v.z["rgb"]),
                                    *pics,
                                    Image.fromarray(marked.astype("B")),
                                ),
                                notes,
                                strict=True,
                            )
                        ]
                    )
            print(action, round(local, 6), round(other, 6), flush=True)
        for k in [0, 1]:
            panel(
                ["Reference", "Earlier", "Fitted", "Gains and losses"],
                (324, 145),
                panels[k * 3 : k * 3 + 3],
            ).save(out / ("views%d.jpg" % k), quality=97, subsampling=0)
        secs = round(monotonic() - t, 2)
        write(
            out / "result.json",
            dict(
                files=[m.seal for m in models],
                before=earlier,
                after=later,
                checks=report,
                seconds=secs,
            ),
        )
        print(tag, secs)
        if any(max(r["outside"], r["local"]) > 0.001 for r in report.values()):
            raise SystemExit("Local motion changed")
    finally:
        for m in models:
            m.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--before", default="live4")
    cli.add_argument("--after", default="live5")
    run(**vars(cli.parse_args()))
