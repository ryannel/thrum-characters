"""Private checks on complete individual captures. No network or generation."""

import sys
import cv2
import numpy as np
from PIL import Image

from krea_camera import CAMERAS
from krea_cast_review import describe, level
from krea_copper import N
from krea_fill import PREV, ROOT, INPUT, fname
from krea_fill_plan import PILOTS, SETTINGS, TURNS, plan
from krea_flash_proof import rgb
from krea_heads import blocks
from krea_review import digest, bank, distance, report, publish
from krea_seed_checks import guard, high_frequency
from krea_seed_export import difference
from krea_seed_review import reception
from krea_switch import FIRST


def photo(n):
    return ROOT / (n + ".png")


def small_marks(image, face):
    """Local intensity minima, inclusive of freckles, pores and grain, at matched scale."""
    aligned = level(image, face, ipd=144)
    values = aligned[:, :, 1].astype("f")
    region = np.zeros(values.shape, bool)
    for x, y, a, b in (
        (-0.29, -0.77, 0.29, -0.51),
        (-0.76, 0.245, -0.47, 0.5),
        (0.47, 0.245, 0.76, 0.5),
    ):
        lft, top, end, bot = np.rint((np.array([x, y, a, b]) + 1.25) * 144).astype(int)
        region[top:bot, lft:end] = True
    depth = cv2.GaussianBlur(values, (0, 0), 3.6) - cv2.GaussianBlur(
        values, (0, 0), 0.95
    )
    peak = region & (cv2.dilate(depth, np.ones((5, 5), "uint8")) == depth)
    return dict(
        pixels=int(region.sum()),
        counts={str(k): int(((depth > k) & peak).sum()) for k in (3, 5, 7)},
        limits=np.percentile(depth[region], [50, 95, 99]).round(3).tolist(),
    )


def inspect(names, quick=False):
    stages = ["looks", "pilots"] + (
        ["turns"] if (ROOT / "chosen.json").exists() else []
    )
    known = {n: r for stage in stages for n, r in plan(stage).items()}
    if not names or not set(names) <= known.keys():
        raise ValueError("Check exposure list")
    result = {}
    seen = set()
    target = bank.read(FIRST / "series/casting.json")["concept"]
    selected = bank.read(PREV / "raw.json")["records"][N]
    for n in names:
        r = reception(n, known[n], directory=ROOT)
        if r["request"] in seen:
            raise ValueError("Repeated request " + n)
        seen.add(r["request"])
        p = photo(n)
        with Image.open(p) as src:
            if src.size != (768, 960):
                raise ValueError("Check resolution")
            src.verify()
        history = bank.read(p.with_suffix(".history"))
        hits = [
            i
            for k, d in history["status"]["messages"]
            if k == "execution_cached"
            for i in d["nodes"]
        ]
        v = n[len(r["group"]) :] if r["inputs"] else None
        if v is not None and v not in CAMERAS:
            raise ValueError(n)
        sampler = history["prompt"][2]["sampler"]["inputs"]
        r.update(
            history=digest(p.with_suffix(".history")),
            size=[768, 960],
            camera=v,
            cachedMiddle="continued" in hits,
            seed=sampler.get("seed", sampler.get("noise_seed")),
            guidance=sampler["cfg"],
            switch=sampler.get("start_at_step"),
        )
        result[n] = r
        if quick:
            continue
        if v is None or v == "front":
            r.update(report(p, True))
            if r["face"]:
                f = r["face"]
                with Image.open(p) as im:
                    pic = im.convert("RGB")
                    describe(pic, r)
                    r["smallMarks"] = small_marks(pic, f)
                r.update(
                    gap=distance(target["face"], f),
                    original=distance(selected["face"], f),
                )
                print(
                    n,
                    r["gap"],
                    r["original"],
                    r["roll"],
                    r["proportions"]["mouthNoseJaw"],
                    [a["detailRMS"] for a in r["skin"]],
                    flush=True,
                )
        if n == "repeatportrait":
            r["earlier"] = difference(PREV / (N + ".png"), p)
            print("Earlier", r["earlier"], flush=True)
    return result


def compare(v, outputs):
    """Use exactly the same skin blocks on a given camera across all methods."""
    if v not in CAMERAS or len(outputs) < 2:
        raise ValueError(v)
    direction = rgb(INPUT / fname(v, "guide"))
    extent = np.any(direction != 0, axis=2)
    off = cv2.distanceTransform((~extent).astype("uint8"), cv2.DIST_L2, 5) > 18
    inward = cv2.distanceTransform(extent.astype("uint8"), cv2.DIST_L2, 5)
    # Compare the first usable border with a point 16 pixels inward
    # along the local inward normal, away from clothes and the frame.
    dy, dx = np.gradient(inward)
    length = np.hypot(dx, dy)
    y, x = np.where((inward > 3) & (inward <= 6) & (length > 0.8))
    inner_x = (
        np.rint(x + 16 * dx[y, x] / length[y, x])
        .astype(int)
        .clip(0, extent.shape[1] - 1)
    )
    inner_y = (
        np.rint(y + 16 * dy[y, x] / length[y, x])
        .astype(int)
        .clip(0, extent.shape[0] - 1)
    )
    pairs = (
        (inward[inner_y, inner_x] > 15)
        & (y > 20)
        & (y < extent.shape[0] - 20)
        & (x > 20)
        & (x < extent.shape[1] - 20)
    )
    mask = extent.copy()
    for a in outputs.values():
        mask &= guard(v, a)
        red = a[:, :, 0].astype(int) > a[:, :, 2] + 12.0
        pairs &= red[y, x] & red[inner_y, inner_x]
    if not mask.any():
        raise ValueError("No common surface")
    # Use the same coordinates on the front and at each steep angle.
    # Omit edges from intensity and count dark marks in the empty surround.
    record = {}
    for n, a in outputs.items():
        light = blocks(a, mask)
        if light.get("blocks", 0) < 2:
            raise ValueError("Too few matching blocks in " + v)
        contrast = high_frequency(outputs["lockone"], a, mask)
        bg = np.median(a[off], axis=0)
        edges = (a.astype("f") - bg).mean(2)
        ink = off & (edges < -16)
        delta = (a[y, x, 1].astype(int) - a[inner_y, inner_x, 1])[pairs]
        record[n] = dict(
            light=light,
            contrast=contrast,
            exterior=int(ink.sum()),
            rimPairs=int(pairs.sum()),
            rimGreen=np.percentile(delta, [10, 50, 90]).round(2).tolist()
            if delta.size
            else None,
        )
    return dict(pixels=int(mask.sum()), results=record)


def pilot(v):
    baseline = {k: rgb(PREV / (k + v + ".png")) for k in ("lockone", "redone")}
    live = {
        k: rgb(photo(k + v))
        for k in SETTINGS
        if photo(k + v).with_suffix(".history").exists()
    }
    d = compare(v, {**baseline, **live})
    print(
        v,
        d["pixels"],
        "pixels",
        d["results"]["lockone"]["light"]["blocks"],
        "blocks",
        flush=True,
    )
    for k, item in d["results"].items():
        print(
            k,
            item["light"]["p05to95"],
            item["contrast"]["photo"],
            item["exterior"],
            flush=True,
        )
    return d


def turns():
    views = {}
    for v in CAMERAS:
        imgs = {k: rgb(PREV / (k + v + ".png")) for k in ("lockone", "redone")}
        imgs.update({k: rgb(photo(k + v)) for k in TURNS})
        views[v] = compare(v, imgs)
    return views


def gallery(role, names, rows):
    values = {label: "fill/" + name for label, name in names.items()}
    return publish(role, values, {"fill/" + n: rows[n] for n in names.values()})


if __name__ == "__main__":
    if sys.argv[1:] == ["--pilots"]:
        data = {v: pilot(v) for v in PILOTS}
        (ROOT / "quick-pilots.json").write_bytes(bank.encode(data))
    else:
        quick = sys.argv[1:] == ["--check"]
        keys = (
            sorted(p.stem for p in ROOT.glob("*.history"))
            if quick or len(sys.argv) == 1
            else sys.argv[1:]
        )
        data = inspect(keys, quick)
        if quick:
            if any(
                {p.stem for p in ROOT.glob("*." + ext)} != set(keys)
                for ext in ("sent", "sha")
            ):
                raise ValueError("Missing or incomplete exposure")
            print(len(data), "unique requests, every final sampler ran")
        else:
            (ROOT / "recent.json").write_bytes(bank.encode(data))
