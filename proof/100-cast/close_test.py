"""Audit driven closures, including asymmetry, full expressions and blends."""

import argparse
import time
import numpy as np
from target import HOME, SUBJECT, write, read, digest
from cache100 import valid
from inspect_master import render
from interior import components
from perform import setup, change, openings
from close_lids import ACTIONS
from rehearsal import combine
from studio import save, board
from glance100 import pose


def cases(full):
    for i, action in enumerate(ACTIONS):
        for blink in (0.0, 0.6, 0.92, 1.0):
            yield {action: 1}, (blink, blink), (0, 0)
        if full:
            next_action = ACTIONS[(i + 1) % len(ACTIONS)]
            for left, right in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.96, 0.96)):
                yield {action: 0.6, next_action: 0.4}, (left, right), (
                    7 * (-1) ** i,
                    4 * (-1) ** (i // 2),
                )


def review(label, level, full=False, thumb=0):
    start = time.monotonic()
    out = HOME / valid(label)
    rec = read(out / "recipes.json")
    keys, rig, v, t, r = setup(out, level)
    window = (v[t, 1].mean(1) > 1555) & (v[t, 2].mean(1) > 66)
    face, material = t[window], r[window]
    sight = v[np.unique(face[material == 2])].mean(0)
    rows = []
    line = []
    photos = []
    driven = "closure" in read(out / "master.json")
    for action, blink, look in cases(full):
        mix = {k: action.get(k, 0) for k in ACTIONS}
        controls = combine(rec["actions"], dict(mix, press=0, blink=0))
        for side, amount in zip(("Left", "Right"), blink):
            target = pose(rig, *look, amount)
            channel = "eyeBlink" + side
            controls[channel] += amount * (1 - controls[channel])
            controls.update(
                {
                    k: v
                    for k, v in target.items()
                    if k.startswith("eyeLook") and k.endswith(side)
                }
            )
        p = change(keys, controls)
        if driven:
            for side, factor in zip(("Left", "Right"), blink):
                for name, weight in mix.items():
                    value = keys[f"Corrective Lid {side} {name.title()}"].value
                    if abs(value - factor * weight) > 1.0e-5:
                        raise ValueError(
                            f"Unconnected {side} {name}: {value} vs {weight*factor}"
                        )
        contacts, _ = components(p, face, material)
        area = openings(p, face, material, v)
        exposed = [a for f, a in zip(blink, area[2::-2]) if f == 1]
        row = dict(
            action=action,
            blink=blink,
            look=look,
            contacts=contacts,
            areas=area[:4],
            leak=sum(exposed),
        )
        rows.append(row)
        if contacts or row["leak"] > 0.05:
            print(row, flush=True)
        if len(action) == 1 and thumb:
            line.append(
                render(
                    p,
                    face,
                    material,
                    focus=sight + [0, 0, 9],
                    span=34,
                    size=(thumb, thumb // 3),
                    yaw=5,
                    pitch=-4,
                    light=43,
                )
            )
            if len(line) == 4:
                photos.append(line)
                line = []
    uncovered = [q for q in rows if q["leak"] > 0.05]
    collisions = [q for q in rows if q["contacts"]]
    if photos:
        save(
            board(
                photos,
                ["Open", "60%", "92%", "Closed"],
                SUBJECT.title + "    /    Eyelid travel",
            ),
            out / f"closure{level}.jpg",
            1975,
        )
    write(
        out / f"closure{level}.json",
        dict(
            source=digest(out / SUBJECT.blend),
            level=level,
            full=full,
            measurements=rows,
            seconds=round(time.monotonic() - start, 3),
        ),
    )
    print(
        "poses",
        len(rows),
        "intersections",
        len(collisions),
        "leaks",
        len(uncovered),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=0)
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--thumb", type=int, default=0)
    review(**vars(cli.parse_args()))
