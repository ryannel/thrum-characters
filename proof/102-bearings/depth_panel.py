"""Audit what each optical signal adds to recovery on known surfaces and photos."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from plates import label, BG, MINT, INK, AMBER, MUTED
from ray_plot import VIEWS
from correspond import REF, BASE, valid, read, checksum, write
from depth_inputs import read_split
from depth_check import stats
from synthetic102 import key
import cv2


PRESETS = ("shared", "individual", "recorded")
CHANNELS = ("material", "ordinal", "normals", "both")
TINT = np.array([MINT, (249, 210, 125), (247, 102, 92), (107, 122, 138)], np.uint8)
PANEL = 280
TALL = 144
X = 160
STEP = 296


def consume(f, receipt):
    if checksum(f) != receipt:
        raise ValueError(f"Unmatched evidence at {f.name}")
    with np.load(f) as a:
        return dict(a)


def sheet(title, sub, captions, footer):
    im = Image.new("RGB", (X + STEP * len(captions), 998), BG)
    g = ImageDraw.Draw(im)
    label(g, (20, 12), title, 25, INK, True)
    label(g, (20, 49), sub, 17, MUTED)
    for i, cap in enumerate(captions):
        label(g, (X + STEP * i, 84), cap, 18, INK, True)
    for i, (k, name) in enumerate(VIEWS.items()):
        label(g, (18, 117 + i * 168), name, 18, INK, True)
    for x, s, c in footer:
        label(g, (x, 963), s, 17, c, True)
    return im, g


def window(local, shape):
    extent = np.ptp(local, 0) + 32
    center = 0.5 * (local.min(0) + local.max(0))
    scale = min(PANEL / extent[0], TALL / extent[1])
    half = np.array([PANEL, TALL]) / (2 * scale)
    a = np.maximum(0, np.minimum(np.array(shape[1::-1]) - 2 * half, center - half))
    return np.column_stack([np.eye(2) * scale, -a * scale])


def show(im, i, j, lens, tile, local=None, cat=None, badge=None):
    pic = cv2.warpAffine(tile, lens, (PANEL, TALL), flags=cv2.INTER_CUBIC)
    if local is not None:
        pic = (pic.astype(float) * 0.56).astype("B")
        points = np.rint(local @ lens[:, :2].T + lens[:, 2]).astype(int)
        for xy, color in zip(points, TINT[cat], strict=True):
            cv2.circle(
                pic,
                tuple(xy),
                max(1, round(1.7 * lens[0, 0])),
                tuple(map(int, color)),
                -1,
            )
    if badge:
        g = ImageDraw.Draw(m := Image.fromarray(pic))
        box = g.textbbox((0, 0), badge)
        w = 11 + round(box[2] * 1.65)
        g.rectangle((0, TALL - 25, w, TALL), fill=BG)
        label(g, (5, TALL - 24), badge, 16, INK, True)
    else:
        m = Image.fromarray(pic)
    im.paste(m, (X + j * STEP, 115 + i * 168))


def control(info, folder, mode, maps, source):
    names = {
        "grin": "original light",
        "opposite": "reverse light",
        "close": "tight input crop",
        "exact": "true normals",
    }
    im, d = sheet(
        "Tooth depth from five views   /   " + names[mode],
        "Known clay head and cameras. Labels are exact. Each number is the 90th percentile error on the same supported rays in that row.",
        ("Enamel only", "Tooth identity", "Normals + enamel", "Identity + normals"),
        [
            (19, "Absolute error", MUTED),
            (180, "Up to 1 mm", MINT),
            (350, "1 to 2 mm", tuple(TINT[1])),
            (521, "Over 2 mm", tuple(TINT[2])),
            (707, "Unmarked pixels excluded from this comparison", MUTED),
        ],
    )
    for i, k in enumerate(VIEWS):
        a = info["scores"][mode][k]
        x = consume(folder / f"{mode}_{k}.npz", a["record"])
        shape = maps[k].ids.shape
        state = "grin" if mode == "exact" else mode
        photo = BASE / "sensor1" / key(state, k) / "image.png"
        if checksum(photo) != source[key(state, k)]["sha"]:
            raise ValueError("Check synthetic image")
        with Image.open(photo) as f:
            img = np.array(f.convert("RGB"))
        m = maps[k].affine.copy()
        m[:, 2] -= source[key(state, k)]["box"][:2]
        clay = cv2.warpAffine(
            img, m, shape[::-1], flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        )
        keep = x["common"]
        pos = x["local"]
        lens = window(pos, shape)
        label(d, (18, 150 + i * 168), str(int(keep.sum())) + " rays", 17, MUTED)
        for j, c in enumerate(CHANNELS):
            err = abs(x[c][keep] - x["truth"][keep])
            n = stats(err)["p90"]
            if n is None or n != a[c]["shared"]["p90"]:
                raise ValueError("Changed measurements")
            show(
                im,
                i,
                j,
                lens,
                clay,
                pos[keep],
                np.digitize(err, [1.0, 2.0], right=True),
                f"{n:.2f} mm",
            )
    return im


def photos(docs, folder, rgb):
    im, d = sheet(
        "Same five smiles   /   three camera estimates",
        "Coloured pixels found the same labelled tooth and similar normals in at least two other views. Counts are conditional support, not accuracy.",
        ("Reference", "Shared solution", "Separate solution", "Recorded cameras"),
        [
            (19, "One set of images", MUTED),
            (241, "Supported", MINT),
            (422, "Unsupported", tuple(TINT[3])),
            (629, "Every column uses the identical origin pixels in its row", MUTED),
        ],
    )
    details = {}
    for i, k in enumerate(VIEWS):
        local = None
        snaps = []
        for j, s in enumerate(PRESETS):
            a = docs["photos"][s]["scores"][k]
            x = consume(folder / f"{s}_{k}.npz", a["record"])
            if local is None:
                local = x["local"]
                lens = window(local, rgb[k].shape)
                label(d, (18, 150 + i * 168), str(len(local)) + " rays", 17, MUTED)
                show(im, i, 0, lens, rgb[k])
            elif not np.array_equal(local, x["local"]):
                raise ValueError("Changed sample positions")
            snaps.append(x)
            show(
                im,
                i,
                j + 1,
                lens,
                rgb[k],
                local,
                np.where(x["valid"], 0, 3),
                str(int(x["valid"].sum())),
            )
        depth = np.stack([a["relative"] for a in snaps])
        span = np.ptp(depth, axis=0)
        xyz = np.stack([a["xyz"] for a in snaps])
        distance = np.max(
            [
                np.linalg.norm(xyz[q] - xyz[w], axis=1)
                for q in range(3)
                for w in range(q)
            ],
            axis=0,
        )
        details[k] = dict(
            rays=len(span),
            individual=[int(a["valid"].sum()) for a in snaps],
            relative=stats(span),
            range_mm=stats(distance),
            within1=int(np.sum(span <= 1.0)),
            within2=int(np.sum(span <= 2.0)),
        )
        label(
            d,
            (18, 178 + i * 168),
            str(int(np.isfinite(span).sum())) + " in all three",
            15,
            AMBER,
        )
    return im, details


def run(tag, source="depth2", channels="information1"):
    from meter102 import synthetic

    tick = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    folder = BASE / valid(source)
    controls = BASE / valid(channels)
    info = read(controls / "audit.json")
    docs = read(folder / "depth.json")
    maps, _, rgb, hashes = read_split()
    if (
        docs["inputs"] != hashes
        or info["source"] != checksum(folder / "depth.json")
        or checksum(REF) != docs["reference"]
    ):
        raise ValueError("Evidence changed")
    raw = synthetic()
    for mode in ("exact", "grin", "opposite", "close"):
        control(info, controls, mode, maps, raw).save(out / (mode + ".png"))
    im, details = photos(docs, folder, rgb)
    im.save(out / "photos.png")
    seconds = round(monotonic() - tick, 2)
    write(
        out / "audit.json",
        dict(
            source=info["source"],
            method=checksum(controls / "audit.json"),
            photos=details,
            seconds=seconds,
        ),
    )
    print(tag, seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="depth2")
    cli.add_argument("--channels", default="information1")
    run(**vars(cli.parse_args()))
