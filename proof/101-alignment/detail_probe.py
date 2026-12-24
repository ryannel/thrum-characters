"""Visible, relightable small-scale motion on a reopened face and fixed source rays."""

import argparse
from pathlib import Path
from time import monotonic
from PIL import Image, ImageDraw
import numpy as np
from plates import label, patch, clay, INK, MUTED, AMBER, BG
from inspection.detail import measure, record
from inspection.records import Record, contract, signature
from registered import evaluate, performance, pairs
from cache100 import valid, ROOT
from target import SUBJECT
from archive101 import CACHE


def signed(v, ok, limit=9.0):
    b = np.clip(v / limit, -1.0, 1.0)
    surface = np.repeat(np.full(b.shape, 127.0, "f")[:, :, None], 3, axis=-1)
    # A signed difference of normals, displayed like opposing illumination.
    surface += b[..., None] * np.float32([115.0, 116.0, 114.0])
    surface[~ok] = (31, 43, 52)
    return Image.fromarray(np.uint8(surface))


def plate(pair, frames, bands, actor, tag, w=342):
    h = round(w * 1.15)
    rect = patch(pair)
    out = Image.new("RGB", (4 * w + 56, 2 * h + 168), BG)
    d = ImageDraw.Draw(out)
    label(
        d,
        (15, 12),
        actor + "    /    " + pair.name.upper() + "    ·    " + pair.bearing,
        23,
        INK,
        True,
    )
    label(
        d,
        (2 * w + 29, 15),
        "Surface change at " + str(bands.scale) + " mm     ·     " + tag,
        19,
        MUTED,
    )
    a, b, noise = bands.change()
    frames[1]
    normal = np.array([0.38, 0.925], "f")
    first = [
        Image.fromarray(pair.rest),
        Image.fromarray(pair.live),
        signed(a @ normal, bands.ok),
        signed((bands.points[1] - bands.points[0]) @ normal, bands.ok),
    ]
    second = [clay(f, pair.plane.step, -37.0) for f in frames] + [
        signed(b @ normal, bands.ok),
        signed((a - b) @ normal, bands.ok),
    ]
    for j, row in enumerate([first, second]):
        tags = [
            ["Rest", "Expression", "Normal estimate", "From estimated depth"],
            [
                "Rest in clay",
                "Expression in clay",
                "Evaluated mesh",
                "Normal estimate − mesh",
            ],
        ][j]
        y = 55 + (h + 39) * j
        for i, col in enumerate(row):
            x = 15 + (w + 8) * i
            label(d, (x, y), tags[i], 18, AMBER if i == 3 and j == 1 else INK, True)
            out.paste(
                col.crop(rect).resize((w, h), Image.Resampling.LANCZOS), (x, y + 27)
            )
    label(
        d,
        (15, 2 * h + 133),
        "Right maps show one signed direction at ±9°. Grey is zero. Dark blue indicates inadequate visibility. Use both directions in the table.",
        16,
        MUTED,
    )
    return out


def add(book, out, case, pair, pose, frames):
    bands = measure(pair, frames, scale=0.84)
    record(book, case, pair.regions, bands)
    op = out / (case.replace("/", "_") + "_detail.jpg")
    plate(pair, frames, bands, book.header["actor"], pose.tag).save(
        op, quality=95, subsampling=0
    )
    book.cases[case]["detail"] = op.name


def run(master, label, actions, level=2, views=None, split="fit"):
    from face_angles import bearings
    from expression import record_pair, plate as wide
    from target import read, HOME
    from rotation_set import name

    start = monotonic()
    out = CACHE / valid(label)
    out.mkdir(exist_ok=False)
    check = split == "reserved"
    here = Path(__file__).parent
    rules = contract(
        [Path(__file__), here / "expression.py", here / "registered.py"]
        + [
            ROOT / "pipeline/inspection" / (m + ".py")
            for m in (
                "score",
                "detail",
                "projection",
                "records",
                "flow",
                "measure",
                "regions",
                "plane",
            )
        ]
    )
    book = None
    for k, pose in performance(master, actions, level):
        if book is None:
            book = Record(
                SUBJECT.home.name, master, pose.sha, split, "frequency", rules
            )
        subset = list(bearings(k, views, check))
        for pair in pairs(k, reserve=check, angles=views, width=648):
            b = pair.bearing
            row = {i: v for i, v in pair.row.items() if i != "seconds"}
            case = book.case(
                k,
                b,
                dict(record=row, level=level, size=pair.plane.size),
                recipe=signature(pose.recipe),
                residual_mm=row["residual_px"][0] * row["pitch"],
            )
            frames, m = evaluate(pair, pose)
            record_pair(book, case, pair, pose, frames, m)
            add(book, out, case, pair, pose, frames)
            op = out / (k + "_" + b + ".jpg")
            wide(pair, frames, m, SUBJECT.stem, master).save(
                op, quality=94, subsampling=0
            )
            book.cases[case]["plate"] = op.name
            subset.remove(b)
            print(case, round(monotonic() - start, 2), flush=True)
        for b in subset:
            d = read(
                HOME
                / "angles"
                / ("reserve" if check else "training")
                / (name(k, b) + ".json")
            )
            case = book.case(
                k,
                b,
                dict(source=d["sha"], neutral=d["parent"], rejected=d["rejected"]),
                rejected=d["rejected"],
            )
            book.add(case, "registration", "camera", "rejected", "mm", coverage=0.0)
    duration = round(monotonic() - start, 2)
    book.save(out, level=level, seconds=duration)
    print(master, len(book.rows), duration)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--actions", nargs="+", default=["smile", "sad", "aa", "oo"])
    cli.add_argument("--views", nargs="+")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--split", choices=["fit", "reserved"], default="fit")
    run(**vars(cli.parse_args()))
