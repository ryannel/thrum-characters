"""Known rigid controls for apparent seam drift under occlusion."""

from time import monotonic
import argparse
from PIL import Image, ImageDraw
from plates import label, INK, BG, MINT, AMBER, MUTED
from cache100 import valid
from windows import frame
import numpy as np
from source_geometry import points
from profile_check import adjusted, lenses, mouth_center
from registered import performance
from cast101 import sources
from inspection.crown_address import screen, crown_ids
from inspection.tooth_junctions import junction, track_name
from inspection.view_conflict import Constellation
from archive101 import CACHE
from target import read, write, HOME
from dataclasses import replace
from scipy.spatial import cKDTree
from inspection.plane import Plane
from inspection.records import checksum


def regions(j):
    return (-1, 1) if j == 0 else ((j - 1, j) if j < 0 else (j, j + 1))


def control(v, t, labels):
    p = {}
    for key in range(-3, 4):
        a, b = regions(key)
        x, y = [v[np.unique(t[labels == i])] for i in [a, b]]
        dist, idx = cKDTree(y).query(x)
        at = np.argmin(dist)
        p[track_name(key)] = (x[at] + y[idx[at]]) / 2.0
    return p


def measure(scene, shot, pose, site, mode, precision=1.0):
    pl = shot.plane
    plane = Plane(
        pl.center,
        pl.pitch,
        tuple(int(n * precision) for n in pl.size),
        pl.step / precision,
    )
    s = replace(shot, plane=plane)
    ids = screen(s, pose, mode)
    xy = {}
    seen = {}
    for key in range(-3, 4):
        j = track_name(key)
        if j not in scene.get(s.bearing, {}):
            continue
        a, b = regions(key)
        first = ids == a
        second = ids == b
        gaps = [junction(first, second, c / plane.step) for c in [0.32, 0.64, 1.12]]
        hits = [q for q in gaps if q is not None]
        if len(hits) < 2:
            continue
        raw = np.median(hits, axis=0)
        x = (
            raw - (np.asarray(plane.size) - 1) * 0.5
        ) * plane.step / plane.pitch + plane.center
        xy[j] = x
        seen[j] = s.camera.project(site[j])[:2]
    return xy, seen


def common(q):
    return {
        k: {j: v for j, v in m.items() if sum(j in a for a in q.values()) >= 2}
        for k, m in q.items()
        if any(sum(j in a for a in q.values()) >= 2 for j in m)
    }


def native(s, x):
    return s.plane.uv(np.asarray(x))


def diagnostic(path, series, pose, act):
    canvas = Image.new("RGB", (1010, 70 + len(series) * 181), BG)
    b = ImageDraw.Draw(canvas)
    label(b, (12, 10), "Same rigid upper teeth   /   " + act, 21, INK, True)
    label(b, (12, 39), "Fixed 3D markers", 17, MINT)
    label(b, (510, 39), "Visible ends of tooth seams", 17, AMBER)
    for i, (s, meas, ideal) in enumerate(series):
        pos = 68 + 181 * i
        label(b, (12, pos), s.bearing, 16, MUTED)
        im = frame(
            s.plane,
            s.camera,
            pose.action,
            pose.tri,
            pose.part,
            -42 if i % 2 == 0 else 42,
        )
        xy = np.array([native(s, q) for q in meas.values()])
        if not len(xy):
            continue
        y = int(np.median(xy[:, 1]))
        y = int(np.clip(y, 98, 302))
        for j, (obs, col) in enumerate(((ideal, MINT), (meas, AMBER))):
            cell = im.copy()
            pen = ImageDraw.Draw(cell)
            for k, raw in obs.items():
                a, c = native(s, raw).round().astype(int)
                pen.ellipse((a - 4, c - 4, a + 4, c + 4), fill=col, outline=BG, width=1)
            canvas.paste(
                cell.crop((48, y - 92, 552, y + 65)).resize(
                    (493, 154), Image.Resampling.LANCZOS
                ),
                (10 + 499 * j, pos + 23),
            )
    canvas.save(path, quality=96, subsampling=0)


def run(
    tag, network="sourcegeo1", trial="precam2", masters=("rimclean1", "teeth2"), level=1
):
    if level not in (0, 1, 2):
        raise ValueError("Check evaluation level")
    tick = monotonic()
    out = CACHE / valid(tag)
    out.mkdir()
    path = CACHE / valid(network) / "network.json"
    book = read(path)
    records = book["records"]
    if trial == "recorded":
        trial_hash = checksum(HOME / valid(records) / "cameras.json")
        cameras = {}
    else:
        cameras = lenses(trial, records)
        trial_hash = checksum(CACHE / valid(trial) / "trial.json")
    if book["outcomes"][trial]["camera"] != trial_hash:
        raise ValueError("Changed cameras")
    shots = list(sources(["smile", "bite"], records))
    for s in shots:
        if (
            s.source != book["photos"][s.action + "_" + s.bearing]["source"]
            or s.split != "fit"
        ):
            raise ValueError("Check measurement source")
    start = mouth_center(records)
    data = {}
    for master in masters:
        data[master] = {}
        for act, pose in performance(master, ["smile", "bite"], level):
            scene = points(book["photos"], "old", act)
            views = [adjusted(s, cameras, records) for s in shots if s.action == act]
            cam = {s.bearing: s.camera for s in views}
            labels = crown_ids(pose)
            fixed = control(pose.neutral, pose.tri, labels)
            active = control(pose.action, pose.tri, labels)
            if max(np.linalg.norm(active[j] - v) for j, v in fixed.items()) > 0.003:
                raise ValueError("Upper arch moved")
            checks = {}
            for mode in ["crowns", "visible"]:
                for factor in [1, 2]:
                    series = [
                        (s, *measure(scene, s, pose, fixed, mode, factor))
                        for s in views
                    ]
                    if mode == "visible" and factor == 1:
                        diagnostic(
                            out / (master + "_" + act + ".jpg"), series, pose, act
                        )
                    coord = common({s.bearing: m for s, m, _ in series})
                    ideal = common({s.bearing: m for s, _, m in series})
                    source = {
                        k: {j: scene[k][j] for j in items} for k, items in coord.items()
                    }
                    result = dict(samples={k: sorted(ids) for k, ids in coord.items()})
                    for key, q in [
                        ("material", ideal),
                        ("seam", coord),
                        ("source", source),
                    ]:
                        if not q:
                            raise ValueError("No matching observations")
                        res = Constellation(cam, q, start).test(floors=False)
                        result[key] = res["means"]
                        if key == "material" and (
                            not res["means"]["fixed"]["n"]
                            or res["means"]["fixed"]["max"] > 1.0e-4
                        ):
                            raise ValueError("Exact projection does not close")
                    checks[mode + str(factor)] = result
                    print(
                        master,
                        act,
                        mode,
                        factor,
                        [
                            (
                                k,
                                round(v["fixed"]["rms"], 2),
                                round(v["excluded_point"]["rms"], 2),
                            )
                            for k, v in result.items()
                            if k != "samples"
                        ],
                        flush=True,
                    )
            data[master][act] = dict(master=pose.sha, level=pose.level, controls=checks)
    write(
        out / "control.json",
        dict(
            version=2,
            network=network,
            source=checksum(path),
            trial=trial,
            trial_hash=trial_hash,
            data=data,
            seconds=round(monotonic() - tick, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--network", default="sourcegeo1")
    cli.add_argument("--trial", default="precam2")
    cli.add_argument("--masters", nargs="+", default=["rimclean1", "teeth2"])
    cli.add_argument("--level", type=int, default=1)
    run(**vars(cli.parse_args()))
