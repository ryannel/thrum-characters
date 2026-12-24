"""Re-check the existing four-view dental sheets on the development cast.

No provider access. Only the optional local SAM stage computes new predictions.
Each crop and mirror is an immutable cache entry, even on an interrupted run.
"""

import argparse
from pathlib import Path
from time import monotonic
from itertools import combinations
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
import cv2
from archive101 import CACHE, ROOT, FIT, VALIDATE, encoder
from cache100 import valid
from target import read, write
from inspection.records import checksum
from inspection.crown_address import anchored
from inspection.paired_edges import compare_edges, polygon, ranking
from inspection.sam import stamp
from inspection.crown_sampler import points, cache_predictions
from inspection.tooth_instances import decode
from plates import label, BG, INK, MINT, AMBER, MUTED

WIDTH = 768
TILES = ("front", "turn", "upper", "lower")
PITCH = (68.0 / WIDTH, 68.0 / WIDTH, 54.0 / WIDTH, 54.0 / WIDTH)
CAST = FIT + VALIDATE


def split(sheet):
    return [
        sheet[y : y + WIDTH, x : x + WIDTH].copy()
        for y in (0, WIDTH)
        for x in (0, WIDTH)
    ]


def archive(actor):
    if actor not in CAST:
        raise ValueError("Check development roster")
    folder = ROOT / "sources" / actor / "performance"
    inputs = {}
    pictures = []
    for stem in ("arches", "arches-mask"):
        path = folder / (stem + ".png")
        sha = checksum(path)
        doc = read(path.with_suffix(".json"))
        if doc["sha256"] != sha:
            raise ValueError("Check archived output")
        for key, expected in doc["inputs"].items():
            if Path(key).name != key:
                raise ValueError("Check provenance")
            source = (
                folder.parent if key in ("mouth-study.png", "stretch.png") else folder
            ) / key
            if checksum(source) != expected:
                raise ValueError(f"Check input {key}")
        inputs[stem] = dict(
            sha=sha, recipe=checksum(path.with_suffix(".json")), sources=doc["inputs"]
        )
        with Image.open(path) as f:
            if f.height != f.width or f.height < WIDTH * 2:
                raise ValueError("Expected a complete square contact sheet")
            sampling = (
                Image.Resampling.NEAREST
                if stem.endswith("mask")
                else Image.Resampling.LANCZOS
            )
            a = np.asarray(f.convert("RGB").resize((WIDTH * 2, WIDTH * 2), sampling))
        pictures.append(split(a))
    return (
        inputs,
        pictures[0],
        [(m > 128).astype("B") @ np.uint8([1, 2, 4]) for m in pictures[1]],
    )


def capture(tag):
    out = CACHE / valid(tag)
    start = monotonic()
    out.mkdir(exist_ok=True)
    file = out / "plates.json"
    if file.exists():
        raise FileExistsError("Keep the previous masks")
    net = encoder(4)
    data = {}
    for actor in CAST:
        inputs, views, labels = archive(actor)
        for i, k in enumerate(TILES):
            key = actor + "_" + k
            photo = views[i]
            enamel = np.isin(labels[i], [1, 2, 3, 4, 5])
            step = PITCH[i]
            runs = []
            for mirror in (False, True):
                sign = -1 if mirror else 1
                src = photo[:, ::sign].copy()
                seeds = points(src, step, enamel[:, ::sign])
                path = out / (key + ("_flip" if mirror else "") + ".npz")
                digest = cache_predictions(net, path, src, seeds)
                runs.append(
                    dict(file=path.name, hash=digest, seeds=len(seeds), mirror=mirror)
                )
            data[key] = dict(inputs=inputs, crop=stamp(photo), runs=runs, step=step)
            print(
                key,
                [r["seeds"] for r in runs],
                round(monotonic() - start, 2),
                flush=True,
            )
    write(file, data)
    print("Elapsed", round(monotonic() - start, 2), flush=True)


def propose(label, tile):
    enamel = np.isin(label, [1, 2, 3, 4, 5])
    if tile == "upper":
        u = enamel
    elif tile == "lower":
        u = np.zeros_like(enamel)
    else:
        central = (label == 1).astype("B")
        v, _ = np.where(central)
        if not len(v):
            raise ValueError("Missing central incisor labels")
        cut = np.percentile(v, 50)
        # Tighten the estimate of the biting plane using central dividing gaps.
        y = np.arange(max(0, round(cut - 34)), min(len(central), round(cut + 34)))
        rows = cv2.GaussianBlur(central.astype("f"), (1, 7), 1.0).sum(1)
        mid = y[np.argmin(rows[y])]
        u = enamel & (np.arange(label.shape[0])[:, None] < mid)
    return dict(
        upper_teeth=SimpleNamespace(likely=u),
        lower_teeth=SimpleNamespace(likely=enamel & ~u),
    )


def decode_case(out, data, actor):
    inputs, views, labels = archive(actor)
    for i, k in enumerate(TILES):
        item = data[actor + "_" + k]
        if inputs != item["inputs"] or item["step"] != PITCH[i]:
            raise ValueError("Check capture")
        parts = decode(out, item, views[i], propose(labels[i], k))
        yield k, views[i], labels[i], parts


def inspect_parts(parts, label):
    groups = []
    for i, d in enumerate(parts):
        y, x = np.where(d.likely)
        classes = np.bincount(label[d.likely], minlength=8)
        signal = classes[[1, 2, 4, 3, 5]]
        cid = int(np.argmax(signal)) + 1
        groups.append(
            dict(
                index=i,
                x=float(x.mean()),
                y=float(y.mean()),
                w=int(np.ptp(x) + 1),
                h=int(np.ptp(y) + 1),
                prob=float(max(signal) / len(x)),
                category=cid,
                agreement=d.agreement,
                jaw=d.arch,
            )
        )
    return sorted(groups, key=lambda g: (g["jaw"], g["x"]))


def slots(parts, label):
    groups = inspect_parts(parts, label)
    result = {}
    for jaw in (5, 6):
        group = [
            k
            for k in groups
            if k["category"] < 4
            and k["jaw"] == jaw
            and k["agreement"] > 0.80
            and k["prob"] > 0.72
        ]
        if [k["category"] for k in group] != [3, 2, 1, 1, 2, 3]:
            print("Insufficient order in jaw", jaw, flush=True)
            continue
        result.update(
            {(jaw, j): parts[k["index"]] for k, j in zip(group, (-3, -2, -1, 1, 2, 3))}
        )
    return result


def original(owner, study):
    base = CACHE / valid(study)
    entry = read(base / "capture.json")
    if owner not in CAST or entry["split"] != "fit":
        raise ValueError("Check capture")
    item = entry["cases"][owner]
    path = ROOT / "sources" / owner / "mouth-study.png"
    if checksum(path) != item["info"]["image"]:
        raise ValueError("Changed original")
    with Image.open(path) as im:
        rgb = np.array(im.convert("RGB").resize((680, 383), Image.Resampling.LANCZOS))
    parts = decode(base, item, rgb, None)
    slots = {(5, i): parts[j] for i, j in anchored(parts).items()}
    return rgb, item["step"], slots


def features(p):
    g = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
    a, b = cv2.SIFT_create(contrastThreshold=0.018).detectAndCompute(g, None)
    return np.float32([q.pt for q in a]), b


def align(one, two):
    def good(a, b):
        matches = cv2.BFMatcher().knnMatch(a, b, k=2)
        return {
            x.queryIdx: x.trainIdx for x, y in matches if x.distance < 0.75 * y.distance
        }

    u, a = one
    v, b = two
    if a is None or b is None or min(len(a), len(b)) < 3:
        return {}
    ab = good(a, b)
    ba = good(b, a)
    pairs = [(i, j) for i, j in ab.items() if ba.get(j) == i]

    if len(pairs) < 3:
        return {}
    p, q = np.array(pairs).T
    M, ok = cv2.estimateAffinePartial2D(
        u[p], v[q], ransacReprojThreshold=3.0, confidence=0.999
    )
    if M is None or ok is None:
        return {}
    valid = ok[:, 0] > 0
    if valid.sum() < 3:
        return {}
    lhs = u[p[valid]]
    rhs = v[q[valid]]
    return dict(
        pairs=len(p),
        reliable=int(valid.sum()),
        area=float(cv2.contourArea(cv2.convexHull(lhs)) / WIDTH**2),
        uv=lhs.tolist(),
        xy=rhs.tolist(),
        matrix=M.tolist(),
    )


def collect(cap, source):
    out = CACHE / valid(cap)
    d = read(out / "plates.json")
    photos = {}
    parts = {}
    rigs = {}
    for owner in CAST:
        inputs, _, _ = archive(owner)
        rgb, step, orig = original(owner, source)
        if inputs["arches"]["sources"]["mouth-study.png"] != checksum(
            ROOT / "sources" / owner / "mouth-study.png"
        ):
            raise ValueError("Check parent")
        key = (owner, "original")
        photos[key] = rgb
        rigs[key] = (step / PITCH[0], orig)
        for k, rgb, lab, segments in decode_case(out, d, owner):
            photos[owner, k] = rgb
            parts[owner, k] = segments
            if k in ("front", "turn"):
                rigs[owner, k] = (1.0, slots(segments, lab))
    return photos, parts, rigs


PROBES = {
    "both": ("front", "turn", (5, 6), "Both rows"),
    "upper": ("front", "turn", (5,), "Upper row"),
    "lower": ("front", "turn", (6,), "Lower row"),
    "original": ("original", "front", (5,), "Input to front"),
    "original_turn": ("original", "turn", (5,), "Input to turn"),
}


def measure(rigs, mode, maximum):
    curves = {
        key: {slot: polygon(getattr(m, mode), factor) for slot, m in p.items()}
        for key, (factor, p) in rigs.items()
    }
    result = {}
    for name, (first, second, jaws, _) in PROBES.items():
        keys = [(jaw, i) for jaw in jaws for i in (-3, -2, -1, 1, 2, 3)]
        if any(
            set(keys) - set(curves[owner, k]) for k in (first, second) for owner in CAST
        ):
            result[name] = dict(status="insufficient")
            continue
        tests = {}
        for owner in CAST:
            tests[owner] = {}
            for other in CAST:
                u, v = curves[owner, first], curves[other, second]
                a = compare_edges(
                    {i: u[i] for i in keys}, {i: v[i] for i in keys}, maximum
                )
                tests[owner][other] = a
        cost = np.array([[tests[k][n]["predicted"] for n in CAST] for k in CAST])
        result[name] = dict(status="measured", trials=tests, **ranking(cost))
    return result


def compare_texture(photos):
    # Similarity RANSAC is only a warning for possible shared texture.
    # It cannot establish that images were copied or share 3D surfaces.
    out = {}
    for k in TILES:
        items = {owner: features(photos[owner, k]) for owner in CAST}
        out[k] = {}
        for a, b in combinations(CAST, 2):
            out[k][a + "_" + b] = align(items[a], items[b])
    return out


def gallery(out, photos, parts):
    board = Image.new("RGB", (1120, 799), BG)
    b = ImageDraw.Draw(board)
    label(b, (14, 9), "Do the same teeth carry through a contact sheet?", 24, INK, True)
    for i, title in enumerate(
        ["Original reference", "Front on sheet", "Turn on sheet"]
    ):
        label(b, (16 + i * 368, 54), title, 18, INK, True)
    for j, owner in enumerate(CAST):
        for i, k in enumerate(("original", "front", "turn")):
            key = owner, k
            p = photos[key]
            if k == "original":
                img = Image.fromarray(p).resize((356, 200), Image.Resampling.LANCZOS)
            else:
                img = (
                    Image.fromarray(p)
                    .crop((0, 160, 768, 592))
                    .resize((356, 200), Image.Resampling.LANCZOS)
                )
            x, y = 16 + 368 * i, 82 + 228 * j
            board.paste(img, (x, y + 24))
            if not i:
                label(b, (x, y), owner.capitalize(), 15, MINT, True)
    label(
        b,
        (16, 771),
        "The same six upper teeth are checked in every view. The lower jaw changes pose in the input.",
        16,
        MUTED,
    )
    board.save(out / "sheet.jpg", quality=96, subsampling=0)
    board = Image.new("RGB", (1320, 1064), BG)
    b = ImageDraw.Draw(board)
    label(
        b,
        (12, 10),
        "Detected regions    /    Check occlusion, splits and missing teeth",
        21,
        INK,
        True,
    )
    for row, owner in enumerate(CAST):
        for col, k in enumerate(TILES):
            key = owner, k
            rgb = photos[key].copy()
            for item in parts[key]:
                contours = cv2.findContours(
                    item.likely.astype("B"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                )[0]
                cv2.drawContours(
                    rgb, contours, -1, MINT if item.arch == 5 else AMBER, 2
                )
            pic = Image.fromarray(rgb)
            if k in ("front", "turn"):
                pic = pic.crop((0, 112, 768, 656))
            x, y = 12 + 328 * col, 48 + 336 * row
            label(b, (x, y), owner.capitalize() + "   /   " + k, 16, MUTED)
            board.paste(
                pic.resize(
                    (312, round(pic.height * 312 / pic.width)), Image.Resampling.LANCZOS
                ),
                (x, y + 23),
            )
    board.save(out / "regions.jpg", quality=96, subsampling=0)


def scores(out, measured):
    board = Image.new("RGB", (1066, 752), BG)
    b = ImageDraw.Draw(board)
    label(
        b, (16, 12), "Can the other view identify the right character?", 24, INK, True
    )
    label(
        b,
        (16, 52),
        "One withheld crown at a time. Smaller errors at its two edges are better. Values in pixels on a 768 px panel.",
        17,
        MUTED,
    )
    for i, (name, (_, _, _, title)) in enumerate(PROBES.items()):
        xx = 16 + 350 * (i % 3)
        yy = 108 + 294 * (i // 3)
        label(b, (xx, yy), title, 20, INK, True)
        d = measured[name]
        if d["status"] != "measured":
            label(b, (xx, yy + 40), "Insufficient coverage", 16, AMBER)
            continue
        for n, k in enumerate(CAST):
            label(b, (xx + 88 + n * 81, yy + 44), k.capitalize(), 16, MUTED)
        for a, k in enumerate(CAST):
            y = yy + 79 + a * 56
            label(b, (xx, y + 10), k.capitalize(), 16, INK)
            for c, metric in enumerate(d["cost"][a]):
                good = c == a
                best = d["closest"][a] == c
                tint = (28, 66, 61) if good else (32, 43, 54)
                x = xx + 78 + c * 81
                b.rounded_rectangle(
                    (x, y, x + 73, y + 46),
                    6,
                    fill=tint,
                    outline=(MINT if good else AMBER) if best else None,
                    width=2,
                )
                label(
                    b,
                    (x + 13, y + 10),
                    f"{metric:.2f}",
                    17,
                    (MINT if good else AMBER) if best else INK,
                    best,
                )
    label(b, (716, 443), "Reading the table", 18, INK, True)
    for i, line in enumerate(
        [
            "Rows show the first photograph.",
            "Columns give the other view.",
            "Green cells pair the same person.",
            "Boxes indicate the closest match.",
            "Orange warns of a wrong match.",
        ]
    ):
        label(b, (716, 484 + i * 31), line, 16, MUTED)
    label(
        b,
        (16, 705),
        "First row compares two panels from each sheet. Second row checks the source portrait against the sheet.",
        16,
        MUTED,
    )
    board.save(out / "identities.jpg", quality=96, subsampling=0)


def run(tag, cap="archivearc1", source="crowncache1"):
    tick = monotonic()
    cv2.setRNGSeed(22)
    d = checksum(CACHE / valid(cap) / "plates.json")
    e = checksum(CACHE / valid(source) / "capture.json")
    photos, parts, rigs = collect(cap, source)
    out = CACHE / valid(tag)
    out.mkdir()
    gallery(out, photos, parts)
    results = {}
    for radius in (8, 18, 30):
        for mode in ("likely", "core", "possible"):
            data = measure(rigs, mode, radius)
            results[mode + str(radius)] = data
            print(radius, mode, [v.get("wins") for v in data.values()], flush=True)
    scores(out, results["likely18"])
    texture = compare_texture(photos)
    data = dict(
        capture=d, source=e, cast=CAST, settings=PROBES, views=results, texture=texture
    )
    write(out / "pairs.json", data)
    print("Elapsed", round(monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--capture", action="store_true")
    cli.add_argument("--cap", default="archivearc1")
    cli.add_argument("--source", default="crowncache1")
    a = cli.parse_args()
    if a.capture:
        capture(a.tag)
    else:
        run(a.tag, a.cap, a.source)
