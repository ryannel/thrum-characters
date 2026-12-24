"""Reopen the articulated copy, turn the camera, and sweep between control states."""

from time import monotonic
import argparse
import numpy as np
from target import HOME, SUBJECT, write, read, digest
from cache100 import valid
from perform import setup, change
from interior import components
from inspect_master import render
from screen100 import reel
from studio import save, board
from articulation100 import blend

STEPS = (
    "jawForward",
    "jawLeft",
    "jawRight",
    "mouthRight",
    "mouthLeft",
    "mouthRollUpper",
    "mouthRollLower",
)


def sweep(label, level, states, steps, movie):
    start = monotonic()
    out = HOME / valid(label)
    keys, rig, v, t, r = setup(out, level)
    rec = read(out / "recipes.json")["actions"]
    lip = v[np.unique(t[r == 4])]
    from inspect_master import evaluated

    _, whole, regions = evaluated(1)
    high = v[whole, 1].min(1) > v[np.unique(t[r == 4]), 1].mean() - 148
    head = whole[high]
    displays = regions[high]
    center = np.array(
        [np.median(lip[:, 0]), np.percentile(lip[:, 1], 40.0), np.max(lip[:, 2])]
    )
    active = (v[t, 1].max(1) > center[1] - 65) & (v[t, 1].min(1) < center[1] + 62)
    tris = t[active]
    tags = r[active]
    if steps < 2 or movie % 2:
        raise ValueError("Check playback")
    size = (movie, round(movie * 0.34) * 2)
    stem = "slide" if tuple(states) == STEPS else "acting"
    path = out / f"{stem}_motion{level}"
    proc = reel(path.with_suffix(".mp4"), size) if movie else None
    samples = []
    stills = []
    previous = {}
    try:
        for i, k in enumerate(states):
            weights = (
                rec[k]["controls"] if k in rec else {k: 1.0} if k != "rest" else {}
            )
            if not set(weights).issubset(keys.keys()):
                raise ValueError(k)
            row = []
            returning = []
            for j in range(steps + 1):
                f = 0.5 - 0.5 * np.cos(j / steps * np.pi)
                mix = (
                    blend(previous, weights, f)
                    if stem == "acting"
                    else blend({}, weights, f)
                )
                p = change(keys, mix)
                hits, _ = components(p, tris, tags)
                a = (i + j / steps) / len(states)
                yaw = 49 * np.sin(a * 2 * np.pi)
                pitch = 15 * np.cos(a * 2 * np.pi + 0.3)
                az = 52 * np.cos(a * 4 * np.pi)
                jaw = float(rig.pose.bones["Jaw"].rotation_euler.x)
                samples.append(
                    dict(
                        state=k,
                        step=j,
                        yaw=yaw,
                        pitch=pitch,
                        light=az,
                        jaw=jaw,
                        contacts=hits,
                    )
                )
                if hits:
                    print(k, j, hits, flush=True)
                if proc:
                    im = render(
                        p,
                        head,
                        displays,
                        focus=center + [0, 0, -1.0],
                        span=86,
                        size=size,
                        yaw=yaw,
                        pitch=pitch,
                        light=az,
                        up=29,
                    )
                    frame = np.asarray(im, dtype=np.uint8).tobytes()
                    proc.stdin.write(frame)
                    if stem == "slide" and j < steps:
                        returning.append(frame)
                    if j in (0, steps // 2, steps):
                        row.append(im.resize((330, 224)))
            if proc:
                for frame in reversed(returning):
                    proc.stdin.write(frame)
            previous = weights
            if row:
                stills.append(row)
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise ValueError("Playback encoding failed")
    if stills:
        save(
            board(
                stills, ["Start", "Midpoint", "End"], "Oral motion   /   Swept light"
            ),
            path.with_suffix(".jpg"),
        )
    failures = sum(bool(s["contacts"]) for s in samples)
    write(
        path.with_suffix(".json"),
        dict(
            source=digest(out / SUBJECT.blend),
            records=samples,
            failures=failures,
            seconds=round(monotonic() - start, 2),
        ),
    )
    print(label, len(samples), failures, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--states", nargs="+", default=STEPS)
    cli.add_argument("--steps", type=int, default=24)
    cli.add_argument("--movie", type=int, default=580)
    sweep(**vars(cli.parse_args()))
