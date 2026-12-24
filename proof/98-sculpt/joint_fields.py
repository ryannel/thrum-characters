"""Audit actual joint contours and local strain in the moving reference, at equal scale."""

import argparse
import numpy as np
from target import SUBJECT, HOME, write
from inspect_master import evaluated, open_file, render
from studio import save, board
from quality import strains, zones
from relief import metrics, instrument
from bind import load
from multires import limit


def row(folder, level=1):
    body, rig = open_file(folder)
    body.modifiers["Sculpt detail"].levels = level
    v, t, r = evaluated(1)
    f = t[r == 0]
    regions = zones(v[f].mean(1))
    info = {}
    frames = []
    for frame, aim, span, yaw, pitch, light in [
        (1, [130, 1288, 33], 374, -31, -10, -14),
        (44, [178, 1298, 35], 340, -32, -17, 46),
        (44, [195, 1288, 54], 304, -134, -11, -24),
        (97, [109, 1071, 5], 370, -69, -12, 48),
        (97, [63, 459, 181], 443, -61, 11, -29),
    ]:
        p = evaluated(frame, False)
        low, high = strains(v, p, f)
        record = {}
        for key in ["shoulder", "neck", "hips", "knee", "hands", "foot"]:
            use = regions == key
            record[key] = [
                round(float(low[use].min()), 4),
                round(float(high[use].max()), 4),
                int((high[use] > 1.65).sum()),
                int((low[use] < 0.44).sum()),
            ]
        info[str(frame)] = record
        frames.append(
            render(
                p,
                t,
                r,
                focus=aim,
                span=span,
                size=(501, 550),
                yaw=yaw,
                pitch=pitch,
                light=light,
                up=28,
            )
        )
    save(board([frames]), folder / "joints.jpg", 2450)
    print(
        folder.name,
        info["44"]["shoulder"],
        info["97"]["shoulder"],
        info["97"]["knee"],
        flush=True,
    )
    return frames, info


def review(labels, name, sources=(), level=1):
    groups = []
    records = {}
    for key in labels:
        frames, meta = row(HOME / key, level)
        groups.append(frames)
        records[key] = meta
    out = HOME / "review"
    save(
        board(
            groups,
            ["Bind", "Reach", "Reverse reach", "Bend", "Knee"],
            f"{SUBJECT.title}        ·        " + "     /     ".join(labels),
        ),
        out / (name + ".jpg"),
        2080,
    )
    if sources:
        fit, x = load()
        sensors = instrument(fit, x)
        for key in sources:
            raw = np.load(HOME / key / "level2.npz")
            v, q = raw["v"], raw["q"]
            records[key] = metrics(limit(v, q), q, sensors)
    write(out / (name + ".json"), dict(details=records, level=level))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", nargs="+")
    cli.add_argument("--name", default="arm")
    cli.add_argument("--sources", nargs="*")
    cli.add_argument("--level", type=int, default=1)
    a = cli.parse_args()
    review(a.label, a.name, a.sources, a.level)
