"""Reproduce the upper arch measurements on the actual installed masters."""

from time import monotonic
import argparse
import numpy as np
from PIL import Image
from cache100 import valid, write, read
from poses109 import load, HOME
from separate109 import pose
from proof109 import picture
from select108 import identities, rendered
from local108 import Model
from joints111 import OUT, IDS, measure
from evidence107 import evidence, patch
from smile104 import panel


def run(tag, first="live3", last="live4"):
    out = OUT / valid(tag)
    out.mkdir()
    t = monotonic()
    files = [load(k) for k in (first, last)]
    before, after = [d[0] for d in files]
    if (
        before["motion"] != after["motion"]
        or before["level"] != 2
        or after["level"] != 2
    ):
        raise ValueError("Check geometry")
    m = Model(before["src"], before["travel"])
    try:
        if m.seal["geometry"] != before["shape"]:
            raise ValueError("Check rig")
        p = []
        for d, poses in files:
            if read(HOME / d["master"] / "master.json")["sha256"] != d["sha"]:
                raise ValueError("Changed file")
            # Deltas in each cache are relative to its own editable neutral.
            s = Model(d["src"], d["travel"])
            try:
                if s.seal["geometry"] != d["shape"]:
                    raise ValueError("Check rig")
                p.append(pose(s, poses["smile"], 0, "live"))
            finally:
                s.close()
        slot = identities(m)
        ts = {i: m.t[slot == i] for i in IDS}
        physical = [measure(q, ts, 0.04)[1] for q in p]
        records = {}
        rows = []
        changes = []
        for k in ("front", "low", "right45", "right", "left"):
            v = m.views["smile"][k]
            obs = evidence(m.f.images[k])
            pics = [picture(m, v, q, 49 if k == "left" else -49)[0] for q in p]
            masks = [rendered(m, q, v, slot)["teeth"] for q in p]
            rec = [obs.compare(label) for label in masks]
            records[k] = rec
            gained = (
                (masks[0] != obs.labels) & (masks[1] == obs.labels) & (obs.labels != 0)
            )
            lost = (
                (masks[0] == obs.labels) & (masks[1] != obs.labels) & (obs.labels != 0)
            )
            z = np.asarray(pics[1]) * 0.48
            z[gained] = [66, 235, 202]
            z[lost] = [255, 164, 59]
            change = Image.fromarray(np.uint8(z))
            y, x = np.where(obs.positive)
            ctr = np.array([0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())])
            display = [Image.fromarray(v.z["rgb"]), *pics, change]
            notes = [
                k,
                *[
                    "%.2f %% paired" % (100.0 - 100.0 * q["wrong"] / q["labelled"])
                    for q in rec
                ],
                "Teal   +%d      Gold   −%d" % (gained.sum(), lost.sum()),
            ]
            rows.append(
                [
                    (patch(a, ctr, (161, 75)), cap)
                    for a, cap in zip(display, notes, strict=True)
                ]
            )
            if k in ("front", "low"):
                sel = obs.positive & (abs(obs.labels) == 1)
                center = np.array(np.where(sel)[::-1]).mean(1)
                changes.append(
                    [
                        (patch(img, center, (82, 58)), desc)
                        for img, desc in zip(display, notes, strict=True)
                    ]
                )
            print(k, [s["wrong"] for s in rec], int(gained.sum()), int(lost.sum()))
        names = ["Reference", "Earlier", "Reshaped", "Tooth identity"]
        panel(names, (386, 180), rows).save(
            out / "views.jpg", quality=97, subsampling=0
        )
        panel(names, (302, 214), changes).save(
            out / "centre.jpg", quality=97, subsampling=0
        )
        seconds = round(monotonic() - t, 2)
        write(
            out / "reopened.json",
            dict(
                files=[before, after],
                physical=physical,
                readings=records,
                seconds=seconds,
            ),
        )
        print(tag, seconds)
    finally:
        m.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--first", default="live3")
    cli.add_argument("--last", default="live4")
    run(**vars(cli.parse_args()))
