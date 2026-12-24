"""Audit every cached geometry estimate, then review independent paired crops.

Offline. Writes private contact sheets and counts. No reconstruction masks.
"""

from collections import Counter
from datetime import datetime
import csv
import argparse
from io import BytesIO
import numpy as np
from PIL import Image, ImageDraw
from cache100 import STORE, REVIEW, LEASE, read, write, folder, exact, valid
from take100 import observation, arrays
from sheet import face, PAPER, INK
from sensitivity import area, fetch
from profiles100 import normalize, deg


def cell(task, field):
    # Draw disparity with a per-window robust scale. Never row-normalize.
    if task == "pointmap":
        dep = field[:, :, 2]
        support = dep[::4, ::4]
        # Sapiens encodes distant padding with negative Z. It is not a physical range.
        finite = support[support > 0]
        if not len(finite):
            raise ValueError("No positive ranges")
        lo, hi = np.percentile(finite, [5, 95])
        a = np.clip((hi - dep) / max(hi - lo, 1.0e-6), 0.0, 1.0)
        pix = np.uint8(np.stack([18 + a * 210, 28 + a * 210, 38 + a * 205], 2))
        pix[dep <= 0] = [11, 22, 32]
    else:
        pix = np.uint8(np.clip((field + 1) * 127.5, 0, 255))
    return Image.fromarray(pix).resize((108, 144), Image.Resampling.LANCZOS)


def paired(a="settle", b="skinfilm"):
    sets = {}
    pitch = []
    for key in [a, b]:
        record, regions = observation(key, "quick")
        meta = read(folder(key) / "inspection.json")
        _, top, _, bottom = meta["margin"]
        if meta["source"] != record["source"]["image.png"] or regions["_crop"][
            "box"
        ] != area(regions["full"]["box"][2:]):
            raise ValueError("Check same camera")
        pitch.append(1710.0 * 1344 * 0.48 / (1344 - top - bottom) / 1024.0)
        for task in ("normal", "pointmap"):
            with arrays(key, "quick", task) as pack:
                sets[key, task] = pack[task + "_crop"]
    if abs(pitch[1] - pitch[0]) > 0.015:
        raise ValueError("Different distances")
    mpp = float(np.mean(pitch))
    field = np.s_[258:435, 239:528]
    quant = lambda x: np.round(np.percentile(abs(x[field]), [50, 90, 99]), 3).tolist()
    result = {"quantiles": [50, 90, 99], "mm_per_px": mpp}
    for model in ("local", "remote"):
        depths = []
        normals = []
        for key in (a, b):

            def get(task):
                return fetch(key, task) if model == "local" else sets[key, task][None]

            depths.append(normalize(get("pointmap"), mpp)[0].mean(0))
            normals.append(get("normal").mean(0))
        result[model] = dict(
            difference_mm=quant(depths[1] - depths[0]),
            difference_deg=quant(deg(*normals)),
        )
        if model == "local":
            local = depths, normals
        else:
            for i, key in enumerate((a, b)):
                result[key] = dict(
                    cross_model_mm=quant(depths[i] - local[0][i]),
                    cross_model_deg=quant(deg(normals[i], local[1][i])),
                )
    return result


def page(keys, task, out):
    labels = list(keys[0][1])
    W = 146 + 112 * len(labels)
    im = Image.new("RGB", (W, 48 + 149 * len(keys)), INK)
    dr = ImageDraw.Draw(im)
    dr.text((7, 13), task, font=face(18, True), fill=PAPER)
    for i, name in enumerate(labels):
        dr.text((140 + 112 * i, 15), name, font=face(15), fill=PAPER)
    for j, (key, content) in enumerate(keys):
        if list(content) != labels:
            raise ValueError("Inconsistent fields")
        dr.text((6, 103 + 149 * j), key, font=face(15), fill=PAPER)
        for i, k in enumerate(labels):
            im.paste(content[k], (140 + 112 * i, 46 + 149 * j))
    b = BytesIO()
    im.save(b, format="JPEG", quality=96, subsampling=0)
    exact(out, b.getvalue())


def memory_since(path, start):
    """Report peak sampled memory during geometry jobs on this lease."""
    if start is None:
        return None
    with path.open() as f:
        rows = csv.reader(f)
        next(rows)
        return max(
            (int(r[1]) for r in rows if r and datetime.strptime(
                r[0], "%Y/%m/%d %H:%M:%S.%f"
            ) >= start),
            default=None,
        )


def review(name, since=None):
    batch = read(STORE / "readings.json")
    duration = Counter()
    runs = Counter()
    fields = Counter()
    target = REVIEW / valid(name)
    for kind, keys in batch.items():
        data = dict(normal=[], pointmap=[])
        for key in keys:
            record, regions = observation(key, kind)
            for task in ("normal", "pointmap", "pose"):
                if task == "pose" and kind == "portrait":
                    continue
                meta = read(folder(key) / kind / (task + ".json"))
                duration[task] += meta["seconds"]
                runs[task] += 1
                views = {}
                with arrays(key, kind, task) as ar:
                    expected = {
                        task if k == "full" else task + k for k in meta["regions"]
                    }
                    if kind == "portrait":
                        expected.add(task + "_flip")
                    if set(ar) != expected:
                        raise ValueError(f"Missing channels {key}")
                    for item in ar:
                        values = ar[item]
                        label = item[len(task) :] or "full"
                        dims = meta["regions"]["full" if label == "_flip" else label]
                        shape = (63, 3) if task == "pose" else (*dims["size"][::-1], 3)
                        if values.shape != shape or not np.isfinite(values).all():
                            raise ValueError(f"Check {key} {item}")
                        fields[task] += 1
                        if task != "pose":
                            views[label] = cell(task, values)
                if views:
                    data[task].append((key, views))
        for task, content in data.items():
            for j in range(0, len(content), 6):
                page(content[j : j + 6], task, target / f"{kind}-{task}-{j // 6}.jpg")
    stats = dict(
        images=sum(map(len, batch.values())),
        jobs=dict(runs),
        fields=dict(fields),
        seconds={k: round(s, 3) for k, s in duration.items()},
        peak_mib=memory_since(LEASE / "second" / "memory.csv", since),
        sensitivity=paired(),
    )
    write(target / "fields.json", stats)
    print(stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", default="fields")
    cli.add_argument("--since", type=datetime.fromisoformat, help="Record peak GPU memory from this UTC time in lease two, e.g. 2026-12-24T05:28")
    args = cli.parse_args()
    review(args.label, args.since)
