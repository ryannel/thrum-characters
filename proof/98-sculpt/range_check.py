"""Cross-channel check with one frozen gauge on all candidate bodies per tile."""

import argparse
import time
import numpy as np
from target import read, HOME, FIT, write
from tiles import fields, boxes, CORE, SHAPE
from tile_check import reference, summary
from contour_layers import source_size
from anatomy_review import camera, meshes
from bind import load
from relief import instrument
from harness.tiles import range_reliability, average, border
from base import unit, ramp
from harness.surface import dot
from harness.orbit import rotate
from raster import interp
from studio import save, board
from PIL import Image


def observation(s, part, bank, region, size, meshdata):
    name = s.view.name
    lens = camera(s.view, region, size)
    broad, ok, _, _ = reference(s.fields, region, size)
    measurements = []
    weight = ok * border(SHAPE) * ramp(0.39, 0.85, broad[:, :, 2])
    for v, t, n in meshdata:
        hit, b, z = lens.raster(v, t, s.cam)
        good = ok & (hit >= 0)
        nr = np.zeros((*ok.shape, 3), dtype="f")
        nr[good] = unit(interp(n, t, hit[good], b[good])) @ rotate(s.cam[None])[0].T
        weight *= good
        measurements.append((nr, z))
    nr, z = measurements[0]
    weight *= ramp(0.36, 0.74, nr[:, :, 2]) * ramp(0.73, 0.96, dot(nr, broad))
    a, b = [
        fields(bank, "pointmap", name, region, part, i)[:, :, 2]
        for i in ("raw", "flip")
    ]
    zfit, score, coefs = range_reliability(a, b, z, weight, lens.pitch)
    return measurements, zfit, score, lens, coefs


def preview(e, valid):
    s = np.clip(e * 310, -1, 1)
    col = (
        np.array([183, 183, 181])
        + np.expand_dims(np.maximum(s, 0), 2) * [68, -59, -130]
        + np.expand_dims(np.maximum(-s, 0), 2) * [-132, -67, 55]
    )
    return Image.fromarray(
        np.where(valid[:, :, None], col, [44, 50, 53]).astype("u1")
    ).resize((339, 452), Image.Resampling.LANCZOS)


def audit(sources, parts, views, tag, level=2, spread=16):
    t0 = time.monotonic()
    bank = read(HOME / "lock.json")
    fit, p = load()
    active = meshes([HOME / src for src in sources], level)
    all_scores = {}
    totals = []
    for s in instrument(fit, p):
        name = s.view.name
        if name not in views:
            continue
        rows = []
        size = source_size(bank, name)
        regs = boxes(s.fields, size)
        all_scores[name] = {}
        for part in parts:
            measurements, zfit, score, lens, coefs = observation(
                s, part, bank, regs[part], size, active
            )
            valid = score > 0.37
            if valid.sum() < 400:
                print(name, part, "reject", coefs, flush=True)
                all_scores[name][part] = dict(score=0, coefficients=coefs)
                continue
            metric = []
            samples = []
            err = []
            for nr, z in measurements:
                diff = np.where(score > 0, zfit - z, 0.0)
                delta = diff - average(diff, score, spread * 0.001 / lens.pitch)
                metric.append(
                    dict(
                        depth_mm=summary(abs(diff[valid]) * 1000),
                        detail_mm=summary(abs(delta[valid]) * 1000),
                    )
                )
                err.append(np.mean(abs(delta[valid])) * 1000)
                samples.append(preview(delta, valid))
            rows.append(samples)
            totals.append(err)
            all_scores[name][part] = dict(
                count=int(valid.sum()),
                coefficients=coefs,
                score=metric,
                detail_l1_mm=np.round(err, 4).tolist(),
            )
            print(name, part, valid.sum(), np.round(err, 3), flush=True)
        if rows:
            panel = board(
                rows,
                title=f"Range   /   {name}      •      detail remaining   /   signed error",
                labels=sources,
            )
            save(panel, HOME / "review" / f"{tag}-{name}.jpg", w=1500)
    avg = np.mean(totals, 0)
    print("mean", avg.round(4), "seconds", round(time.monotonic() - t0, 1))
    write(
        HOME / "review" / f"{tag}.json",
        dict(
            sources=sources,
            level=level,
            spread_mm=spread,
            parts=parts,
            mean=avg.tolist(),
            scores=all_scores,
            seconds=time.monotonic() - t0,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("sources", nargs="+")
    cli.add_argument("--views", nargs="+", default=FIT, choices=FIT)
    cli.add_argument("--parts", nargs="+", default=CORE, choices=CORE)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--spread", type=float, default=16)
    audit(**vars(cli.parse_args()))
