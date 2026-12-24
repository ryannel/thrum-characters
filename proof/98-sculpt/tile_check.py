"""Compare fine views to full-performer calibration, mirrored input and archived control."""

import argparse
import time
import numpy as np
from PIL import Image
import cv2
from tiles import make_frame, fields, SHAPE, BANK
from target import SUBJECT, read, read_fields, write, HOME, FIT
from base import unit
from harness.surface import dot
from studio import image, save, board


def resample(src, box, size, shape=SHAPE):
    yy, xx = np.indices(shape, dtype="f")
    uv = (np.stack([xx, yy], axis=-1) + 0.5) * (
        (np.array(box[2:]) - box[:2]) / shape[::-1]
    ) + box[:2]
    grid = (uv * np.array(src.shape[:2][::-1]) / size - 0.5).astype("f")
    return cv2.remap(src.astype("f"), grid, None, cv2.INTER_LINEAR)


def reference(data, box, size):
    ok = resample(data["valid"], box, size) > 0.97
    exclude = resample(data["exclude"], box, size) > 0
    mask = resample(data["mask"], box, size) > 0.5
    norm = unit(resample(data["normal"], box, size))
    return norm, ok & ~exclude & (norm[:, :, 2] > 0.37), mask, exclude


def disagreement(a, b):
    return np.degrees(np.arccos(np.clip(dot(a, b), -1, 1)))


def shade(n, m, e, light=-62):
    base = np.where(e[:, :, None], [0.13, 0.37, 0.57], [0.866, 0.822, 0.752]).astype(
        "f"
    )
    return image(
        (m.astype("i") - 1, None, np.zeros_like(m, dtype="f"), n, 1),
        base=base,
        light=light,
        ao=False,
    )


def summary(x):
    return np.round(np.percentile(x, [10, 50, 90]), 3).tolist() if len(x) else None


def measure(view, parts, precision, depth=False, save_image=True):
    start = time.monotonic()
    bank = read(HOME / "lock.json")
    original, regions = make_frame(view, bank)
    data = read_fields(view)
    report = {}
    out = BANK / "checks" / precision
    out.mkdir(exist_ok=True, parents=True)
    for name in parts:
        box = regions[name]
        native = original.crop(tuple(box)).resize(SHAPE[::-1], Image.Resampling.LANCZOS)
        broad, ok, mask, excl = reference(data, box, original.size)
        if name == "control":
            from details import window

            w = window(view, "_crop")
            if not np.all(w["box"] == box):
                raise ValueError("Mismatched control")
            broad = unit(w["normal"])
            ok &= broad[:, :, 2] > 0.37
        a, b = [
            unit(fields(bank, "normal", view, box, name, flip, precision))
            for flip in ("raw", "flip")
        ]
        local = unit(a + b)
        stat = dict(
            valid=int(ok.sum()),
            original=summary(disagreement(broad, a)[ok]),
            mirrored=summary(disagreement(a, b)[ok]),
            fused=summary(disagreement(broad, local)[ok]),
        )
        if depth:
            u, v = [
                fields(bank, "pointmap", view, box, name, flip, precision)[:, :, 2]
                for flip in ("raw", "flip")
            ]
            stat["z"] = summary(u[ok])
            stat["z_flip"] = summary(v[ok])
            d = u[ok]
            c = v[ok]
            x = np.column_stack([d, np.ones(len(d))])
            coef = np.linalg.lstsq(x, c, rcond=None)[0]
            stat["resid"] = summary(abs(x @ coef - c) * 1000)
            stat["gain"] = float(coef[0])
        if save_image:
            row = [native] + [shade(n, mask, excl) for n in (broad, a, b)]
            panel = board(
                [row],
                title=f"{SUBJECT.title}          {view}     {name}         •         camera normals     /     one light",
                labels=[
                    "Reference",
                    "5B   /   archive",
                    "1B    /   local",
                    "1B    /    mirrored back",
                ],
            )
            save(panel, out / f"{view}_{name}.jpg", w=1760)
        report[name] = stat
        print(view, name, stat, flush=True)
    write(
        out / (view + "-" + parts[0] + ".json"),
        dict(measurements=report, seconds=round(time.monotonic() - start, 2)),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--views", nargs="+", choices=FIT, default=["front"])
    cli.add_argument("--parts", nargs="+", default=["control", "knees", "elbow_l"])
    cli.add_argument("--precision", default="float16")
    cli.add_argument("--depth", action="store_true")
    cli.add_argument("--stats-only", action="store_true")
    args = cli.parse_args()
    for view in args.views:
        measure(view, args.parts, args.precision, args.depth, not args.stats_only)
