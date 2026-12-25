"""Independently sample the optical seal on a shifted, wider viewing lattice."""

import argparse
from time import monotonic
import numpy as np
from scipy.spatial.transform import Rotation
from data107 import valid, write, OUT
from seal_check import CLOSED
from registered import performance, recorded
from harness.stage import Lens
from inspection.seal_visibility import measure
from raster import raster


def run(tag, masters, levels=(1, 2), step=0.05, gate=False, probe=False):
    if not 0.015 <= step <= 0.15:
        raise ValueError("Check screen pitch")
    t0 = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    _, d, _ = recorded("angles")
    site = d["limit"][[474, 493]].mean(0)
    size = tuple(map(int, np.rint([88.0 / step, 43.0 / step])))
    center = (np.array(size) - 1.0) * 0.5 + [0.27, -0.19]
    yaws = np.linspace(-68.0, 68.0, 11)
    pitches = np.arange(-57.0, 37.0, 10.0)
    if probe:
        center = (np.array(size) - 1.0) * 0.5 + [-0.37, 0.11]
        yaws = np.linspace(-70.5, 71.0, 12)
        pitches = np.array(
            [-60.5, -54.0, -50.5, -43.0, -35.0, -20.0, -2.0, 13.5, 29.0, 42.5]
        )
    table = {}
    failed = False
    for master in masters:
        scores = {}
        for level in levels:
            for i, (act, pose) in enumerate(
                performance(valid(master), CLOSED[1:], level)
            ):
                for name, p in ([("rest", pose.neutral)] if not i else []) + [
                    (act, pose.action)
                ]:
                    a = []
                    for pitch in pitches:
                        for yaw in yaws:
                            R = (
                                Rotation.from_euler("YX", [yaw, -pitch], degrees=True)
                                .as_matrix()
                                .T
                            )
                            c = Lens(np.array(size), R, site, 1.0 / step, center, 0.0)
                            h, _, _ = raster(c.project(p), pose.tri, *size)
                            part = np.where(h < 0, 0, pose.part[h])
                            # Keep the aperture coverage and material checks
                            # without interpolating normals outside the mouth.
                            if not np.any(part >= 5):
                                sample = part[::4, ::4]
                                record = measure(sample, step * 4)
                            else:
                                record = measure(part, step)
                            visible = record["areas"]["oral"]
                            if visible["samples"]:
                                a.append(
                                    dict(pitch=pitch, yaw=yaw, areas=record["areas"])
                                )
                    scores[f"{level}/{name}"] = a
                    if a:
                        failed = True
                    worst = max([0.0] + [e["areas"]["oral"]["area"] for e in a])
                    print(
                        master,
                        level,
                        name,
                        len(a),
                        worst,
                        round(monotonic() - t0, 2),
                        flush=True,
                    )
        table[master] = dict(asset=pose.sha, scores=scores)
    write(
        out / "audit.json",
        dict(
            step=step,
            center=center.tolist(),
            site=site.tolist(),
            yaw=yaws.tolist(),
            pitch=pitches.tolist(),
            results=table,
            seconds=round(monotonic() - t0, 2),
        ),
    )
    if failed and gate:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("masters", nargs="+")
    cli.add_argument("--levels", nargs="+", type=int, choices=[0, 1, 2], default=[1, 2])
    cli.add_argument("--step", type=float, default=0.05)
    cli.add_argument("--gate", action="store_true")
    cli.add_argument("--probe", action="store_true")
    run(**vars(cli.parse_args()))
