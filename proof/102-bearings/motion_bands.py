"""On the identical tracked skin, separate facial motion from light changes."""

import argparse
from time import monotonic
import numpy as np
from correspond import BASE, ORDER, checksum, write, valid, read
from truth102 import Rig
from inspection.material_band import Chart
from inspection.detail import rms, cosine
from meter102 import synthetic
from sensor_audit import bank, zones
from synthetic102 import key
from plates import label, BG, MINT, INK, AMBER, MUTED
from ray_plot import VIEWS
from PIL import Image, ImageDraw
from raster import interp, raster
import cv2


NAMES = ("Observed shape", "Image estimate", "Shape unchanged", "Residual")
DESCRIPTIONS = ("All motion", "Broad movement", "Local folds", "Fine relief")
MODES = ("still", "grin", "opposite")
SCALES = (0.38, 1.14, 3.42)


def fields(surface, maps):
    before, grin, other = (maps[k] for k in MODES)
    if not (
        np.array_equal(before["ids"], grin["ids"])
        and np.array_equal(grin["ids"], other["ids"])
        and np.array_equal(grin["p"], other["p"])
    ):
        raise ValueError("Check visibility and fixed vertex order")
    valid = before["ok"] & grin["ok"] & other["ok"] & np.isfinite(surface.spacing)
    actual = grin["n"] - before["n"]
    a, b = grin["measured"] - before["measured"]
    est = 0.5 * (a + b)
    ripple = other["measured"].mean(0) - grin["measured"].mean(0)
    values = np.rad2deg(np.column_stack([actual, est, ripple, 0.5 * (a - b)]))
    yield "total", values, valid
    fine, mid, base = (surface.blur(values, valid, w) for w in SCALES)
    for k, b, w in (
        ("broad", base, SCALES[2]),
        ("fold", mid.difference(base), SCALES[1]),
        ("fine", fine.difference(mid), SCALES[0]),
    ):
        yield k, b.value, valid & (b.support > 0.8) & (b.spacing <= 2.0 * w)


def measurements(ids, names, values, keep):
    out = {}
    for k, sel in zones(dict(ids=ids), names):
        mask = sel & keep
        count = int(mask.sum())
        if count < 30:
            out[k] = dict(count=count)
            continue
        a, b, light, flip = np.hsplit(values[mask], 4)
        scores = dict(
            true=rms(a),
            estimated=rms(b),
            cosine=cosine(a, b),
            error=rms(a - b),
            light=rms(light),
            mirror=rms(flip),
        )
        out[k] = dict(count=count, **{j: round(float(u), 4) for j, u in scores.items()})
    return out


def tile(p, t, ok, v, trans, side):
    f = t[ok[t].all(1)]
    xy = p.copy()
    xy[:, :2] = xy[:, :2] @ trans[:, :2].T + trans[:, 2]
    hit, b, _ = raster(xy, f, side, side)
    field = interp(np.where(ok[:, None], v, 0.0).astype("f"), f, hit, b)
    return hit >= 0, field


def swatch(norm, maxval, ok):
    bounds = np.array([0.0, 0.125, 0.375, 0.7, 1.0]) * maxval
    scheme = np.array(
        [(36, 47, 63), (35, 88, 117), (42, 156, 162), (167, 218, 162), (254, 190, 118)]
    )
    out = np.stack([np.interp(norm, bounds, row) for row in scheme.T], -1).astype("B")
    out[~ok] = BG
    return Image.fromarray(out)


def frame(maps, surface, t, names, k):
    grin = maps["grin"]
    p = grin["p"]
    area = (
        np.isin(
            grin["ids"],
            [
                i
                for i, n in enumerate(names, 1)
                if n.split(".")[0]
                in (
                    "lip",
                    "nose",
                    "lower_lid",
                    "lid",
                    "malar",
                    "temple",
                    "outer_eye",
                    "brow",
                    "forehead",
                    "chin",
                )
            ],
        )
        & grin["ok"]
    )
    if area.sum() < 300:
        raise ValueError("Insufficient visible face")
    box = np.percentile(p[area, :2], [0.4, 99.6], axis=0)
    side = 320
    a = side / (1.06 * np.max(box[1] - box[0]))
    trans = np.column_stack([np.eye(2) * a, side / 2.0 - a * box.mean(0)])
    im = Image.new("RGB", (1510, 1476), BG)
    g = ImageDraw.Draw(im)
    label(
        g,
        (18, 15),
        "Neutral to smile     /     " + VIEWS[k] + "     /     known geometry",
        25,
        INK,
        True,
    )
    label(
        g,
        (18, 54),
        "Change in surface direction on the same skin. The third column changes the light while the smile stays fixed. Blank areas lack shared support.",
        17,
        MUTED,
    )
    for j, title in enumerate(NAMES):
        label(g, (181 + 330 * j, 97), title, 18, INK, True)
    report = {}
    for i, (tag, values, valids) in enumerate(fields(surface, maps)):
        scores = measurements(grin["ids"], names, values, valids)
        report[tag] = scores
        y = 131 + i * 328
        lim = (26, 18, 9, 5)[i]
        label(g, (16, y + 14), DESCRIPTIONS[i], 18, INK, True)
        label(g, (16, y + 47), f"0 to {lim} degrees", 16, MUTED)
        im.paste(
            swatch(
                np.linspace(0, lim, 140)[None, :].repeat(9, 0),
                lim,
                np.ones((9, 140), bool),
            ),
            (16, y + 80),
        )
        label(g, (16, y + 104), f"{int(valids.sum()):,} vertices", 15, MUTED)
        a, b, c, _ = np.hsplit(values, 4)
        ok, pan = tile(p, t, valids, np.c_[a, b, c, a - b], trans, side)
        for j, vals in enumerate(np.split(pan, 4, -1)):
            im.paste(swatch(np.linalg.norm(vals, axis=-1), lim, ok), (181 + 330 * j, y))
    label(
        g,
        (17, 1448),
        "Small-angle units. Each row has its own range. The last column also detects movement in the wrong direction.",
        16,
        MUTED,
    )
    return im, report


def run(tag, source="tracks1"):
    tic = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    shots = synthetic()
    tracks = read(BASE / valid(source) / "tracks.json")
    base = Rig("calm2")
    t = base.t[base.part == 1]
    chart = Chart(base.v, t)
    if not np.allclose(
        base.cams["front"].project(base.v),
        np.load(BASE / source / "still_front.npz")["p"],
        rtol=1.0e-6,
        atol=0.001,
    ):
        raise ValueError("Mismatch on control geometry")
    results = {}
    for k in ORDER:
        maps = {
            m: bank(source, m, k, shots[key(m, k)], tracks, base.cams[k]) for m in MODES
        }
        picture, scores = frame(maps, chart, t, tracks["areas"], k)
        picture.save(out / (k + ".png"))
        results[k] = dict(pins={m: v["pins"] for m, v in maps.items()}, rows=scores)
        print(k, round(monotonic() - tic, 2), flush=True)
    secs = round(monotonic() - tic, 3)
    write(
        out / "audit.json",
        dict(
            source=checksum(BASE / source / "tracks.json"),
            scales=SCALES,
            seconds=secs,
            views=results,
        ),
    )
    print(tag, secs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="tracks1")
    run(**vars(cli.parse_args()))
