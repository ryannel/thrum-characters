"""Evaluate the actual two eye bones together with the eyelid controls."""

import argparse
import time
import numpy as np
from target import HOME, SUBJECT, write, digest
from inspect_master import render
from studio import save, board
from perform import setup, change
from interior import components
from rig_shapes import rotation
from raster import raster


def sequence():
    # Closed, speaking and counterposed states never share a single key.
    for yaw, pitch in (
        (0, 0),
        (-15, 0),
        (15, 0),
        (0, 12),
        (0, -12),
        (-11, 9),
        (11, -9),
    ):
        for blink in (0.0, 0.48, 0.78, 1.0):
            yield yaw, pitch, blink


def pose(rig, yaw, pitch, blink):
    shape = {}
    for side, sign in (("Left", 1), ("Right", -1)):
        rotation(rig, "Eye" + side, [-pitch, yaw, 0])
        shape["eyeBlink" + side] = blink
        if yaw:
            direction = "Out" if yaw * sign > 0 else "In"
            shape["eyeLook" + direction + side] = min(1.0, abs(yaw) / 22.0) * (
                1 - blink
            )
        if pitch:
            direction = "Up" if pitch > 0 else "Down"
            shape["eyeLook" + direction + side] = min(1.0, abs(pitch) / 18.0) * (
                1 - blink
            )
    return shape


def apertures(p, t, r, centre):
    k = 9
    shape = (984, 234)
    xy = (p - centre) * [k, -k, 1] + [(shape[0] - 1) / 2, (shape[1] - 1) / 2, 0]
    hits, _, z = raster(xy, t, *shape)
    col = np.where(hits >= 0, r[hits], 0)
    ret = []
    for a, d in zip(np.split(col, 2, axis=1), np.split(z, 2, axis=1)):
        y, x = np.nonzero(a == 3)
        opening = (a >= 1) & (a <= 3)
        pupil = [round(x.mean() / k, 3), round(y.mean() / k, 3)] if len(x) else []
        report = dict(
            pupil=pupil,
            area=round(opening.sum() / k**2, 3),
            iris=round((a == 2).sum() / k**2, 3),
        )
        if opening.any():
            rows = np.nonzero(opening.any(1))[0]
            slope = []
            for row in rows:
                u = d[row]
                edge = np.flatnonzero(np.diff(opening[row]))
                if len(edge):
                    slope.extend(abs(u[edge + 1] - u[edge]).tolist())
            report.update(
                width=round(float(np.ptp(np.where(opening)[1]) + 1) / k, 3),
                gap=np.percentile(slope, [50, 90, 100]).round(3).tolist(),
            )
        ret.append(report)
    return ret


def run(label, level, tag):
    start = time.monotonic()
    out = HOME / label
    keys, rig, v, tri, r = setup(out, level)
    ix = np.unique(tri[r == 2])
    centre = v[ix].mean(0)
    front = v[tri].mean(1)
    sub = np.all(np.abs(front - centre) < np.array([60, 25, 40]), axis=1)
    tri, r = tri[sub], r[sub]
    ids = np.unique(tri)
    tri = np.searchsorted(ids, tri)
    rows = []
    records = []
    for yaw, pitch, blink in sequence():
        weights = pose(rig, yaw, pitch, blink)
        p = change(keys, weights)[ids]
        contacts, pairs = components(p, tri, r)
        report = dict(
            pose=[yaw, pitch, blink],
            contacts=contacts,
            metrics=apertures(p, tri, r, centre),
        )
        if contacts:
            point = p[tri[pairs]].mean((1, 2))
            report["region_mm"] = (
                np.percentile(point, [0, 100], axis=0).round(2).tolist()
            )
        records.append(report)
        if blink == 0.0:
            rows.append([])
        rows[-1].append(
            render(
                p,
                tri,
                r,
                focus=centre,
                span=31,
                size=(635, 192),
                yaw=0,
                pitch=0,
                light=43,
            )
        )
    elapsed = round(time.monotonic() - start, 3)
    path = out / (tag + str(level))
    save(
        board(
            rows,
            ["Open", "Closing", "Late", "Sealed"],
            f"{SUBJECT.title}     /     Independent gaze · level {level}",
        ),
        path.with_suffix(".jpg"),
        1910,
    )
    write(
        path.with_suffix(".json"),
        dict(source=digest(out / SUBJECT.blend), records=records, seconds=elapsed),
    )
    print(
        "contact frames",
        sum(bool(x["contacts"]) for x in records),
        "of",
        len(records),
        "closed area",
        max(max(m["area"] for m in x["metrics"]) for x in records if x["pose"][2] == 1),
        "rest",
        records[0]["metrics"][0],
        "seconds",
        elapsed,
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--tag", default="glance")
    run(**vars(cli.parse_args()))
