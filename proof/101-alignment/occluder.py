"""Preserve blocked views and identify the occluding anatomy on a reopened take."""

import argparse
from pathlib import Path
from time import monotonic
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw
from target import write, SUBJECT
from cache100 import valid, ROOT
from archive101 import CACHE
from interaction import Stage
from coupled_film import optics, camera
from screen100 import reel, FPS
from studio import buffer, image
from inspection.coupling import local
from inspection.sight import majority, measure
from inspection.records import Record, contract
from plates import label, INK, BG, MINT, AMBER, MUTED

PAL = np.array(
    [
        [0.805, 0.802, 0.785],
        [0.86, 0.85, 0.82],
        [0.28, 0.30, 0.31],
        [0.045, 0.047, 0.05],
        [0.91, 0.89, 0.83],
        [0.48, 0.43, 0.42],
        [0.53, 0.49, 0.45],
    ],
    "f",
)
DIM = (1470, 676)
SIZE = 482


def draw(p, t, group, focus, span, yaw, pitch, light):
    g = buffer(p, t, focus, span, (SIZE, SIZE), yaw, pitch)
    return g[0], image(g, light=light, up=26, base=PAL[group[g[0]]])


def classify(stage):
    g = stage.tags.copy()
    # Leave natural self-occlusion by other head structures in place.
    for name in set(g):
        if name.startswith(("left_", "right_")):
            continue
        region = name.split(".")[0]
        if region in ("eye", "iris", "pupil"):
            g[g == name] = "globe"
        elif region in ("lip", "corner"):
            g[g == name] = "lips"
        else:
            g[g == name] = region
    names, ids = np.unique(g, return_inverse=True)
    ids = ids.ravel()
    head = np.array([not n.startswith(("left_", "right_")) for n in names])
    return names, ids, head


def query(p, t, part, names, codes, focus, span, yaw, pitch, light, include):
    h, a = draw(p, t, part, focus, span, yaw, pitch, light)
    k, b = draw(p, t[include], part[include], focus, span, yaw, pitch, light)
    seen = measure(h, k, codes, include, names, span / SIZE)
    return seen, a, b


def marked(m, b):
    arr = np.array(b)
    arr[m.blocked] = np.uint8(arr[m.blocked] * 0.37 + np.array((231, 122, 42)) * 0.63)
    return Image.fromarray(arr)


def overall(s):
    keys = ("lips", "tongue", "teeth", "gums")
    values = [s.rows[k] for k in keys if k in s.rows]
    total = sum(x["available"] for x in values)
    return sum(x["covered"] for x in values) / total if total > 0 else None


def plate(a, b, c, frame, name, view, first, last):
    canvas = Image.new("RGB", DIM, BG)
    d = ImageDraw.Draw(canvas)
    label(
        d,
        (15, 14),
        f"{SUBJECT.stem}    /    {name.title()}    ·    Frame {frame:03d}",
        24,
        INK,
        True,
    )
    label(d, (995, 21), "Camera visibility    /    Same instant", 19, MUTED)
    for i, (im, title) in enumerate(
        [
            (a, "Performed view"),
            (b, "Isolated head    ·    Blocked in orange"),
            (c, "Opposite bearing    ·    Light reversed"),
        ]
    ):
        x = 6 + 488 * i
        canvas.paste(im, (x, 94))
        label(d, (x + 8, 59), title, 19, INK, True)
    for x, title, f in ((14, "Mouth blocked", first), (992, "Other view", last)):
        label(
            d,
            (x, 591),
            title + "    " + (f"{f:.1%}" if f is not None else "hidden"),
            19,
            AMBER if f is None or f > 0.03 else MINT,
            True,
        )
    label(d, (504, 591), f"Bearing {view:+.1f}°", 18, INK)
    label(
        d,
        (15, 634),
        "Measured against the head alone in each camera. The alternate angle leaves the original failure on the record.",
        17,
        MUTED,
    )
    return canvas


def run(master, label_name, level=1, start=1, end=None):
    tick = monotonic()
    stage = Stage(master, level)
    end = end or stage.end
    if not 1 <= start <= end <= stage.end:
        raise ValueError("Check time range")
    folder = CACHE / valid(label_name)
    folder.mkdir()
    focus, scale = optics(stage)
    span = 260.0 * scale
    names, ids, head = classify(stage)
    results = []
    best = {}
    film = reel(folder / "camera.mp4", DIM)
    try:
        for i in range(start, end + 1):
            p, t, j, R, _, row = stage.authored(i)
            p = local(p, stage.origin, j["Head"][0], R)
            codes = majority(ids, t)
            include = head[codes]
            _, light, yaw, pitch = camera(i, len(stage.track))
            args = (p, t, stage.part, names, codes, focus, span)
            a, main, solo = query(*args, yaw, pitch, light, include)
            b, other, _ = query(*args, -yaw, pitch, -light, include)
            first, last = overall(a), overall(b)
            c = plate(main, marked(a, solo), other, i, row["action"], yaw, first, last)
            film.stdin.write(np.asarray(c).tobytes())
            group = "reach" if i <= 57 else "bend" if i <= 110 else "return"
            result = dict(
                frame=i - start + 1,
                source=i,
                action=row["action"],
                rig=row["rig"],
                yaw=float(yaw),
                pitch=float(pitch),
                case=group,
                primary=a.rows,
                alternate=b.rows,
                mouth=first,
                other=last,
            )
            results.append(result)
            for name in ("whole", group):
                if name not in best or (first or 0.0) > best[name][0]:
                    best[name] = (first or 0.0, c, result)
            if (first or 0.0) > 0.01 or i % 20 == 0 or i in (start, end):
                print(i, first, last, round(monotonic() - tick, 2), flush=True)
    finally:
        film.stdin.close()
        if film.wait():
            raise ValueError("Check clip")
    write(folder / "visibility.json", results)
    here = Path(__file__).parent
    rules = contract(
        [
            Path(__file__),
            here / "interaction.py",
            here / "coupled_film.py",
            ROOT / "pipeline/inspection/sight.py",
            ROOT / "pipeline/inspection/regions.py",
            ROOT / "proof/98-sculpt/studio.py",
        ]
    )
    book = Record(SUBJECT.stem, master, stage.sha, "stress", "sight", rules)
    for name, (peak, im, pick) in best.items():
        v = [r for r in results if name == "whole" or r["case"] == name]
        file = name + "_blocked.jpg"
        im.save(folder / file, quality=95, subsampling=0)
        case = book.case(
            name,
            "body",
            dict(
                start=start,
                end=end,
                level=level,
                delivery=stage.track,
                bones=[a["rig"] for a in v],
            ),
            plate=file,
            clip="camera.mp4",
            frame=pick["frame"],
            fps=FPS,
            duration=len(results),
        )
        for zone in (
            "mouth",
            "lips",
            "teeth",
            "tongue",
            "globe",
            "lid",
            "malar",
            "chin",
            "brow",
            "forehead",
        ):
            for channel, metric in (("primary", "mouth"), ("alternate", "other")):
                rows = [
                    r
                    for r in v
                    if (
                        r[metric] is not None
                        if zone == "mouth"
                        else r[channel].get(zone, {}).get("samples", 0) >= 12
                    )
                ]
                if not rows:
                    book.add(case, zone, channel, "insufficient", "%", coverage=0.0)
                    continue

                def rate(r):
                    return (
                        r[metric] if zone == "mouth" else r[channel][zone]["fraction"]
                    )

                worst = max(rows, key=rate)
                blockers = Counter()
                for z in (
                    ["lips", "teeth", "tongue", "gums"] if zone == "mouth" else [zone]
                ):
                    blockers.update(worst[channel].get(z, {}).get("blockers", {}))
                percent = 100.0 * rate(worst)
                book.add(
                    case,
                    zone,
                    channel,
                    (
                        "failed"
                        if percent > 10.0
                        else "inspect" if percent > 1.0 else "close"
                    ),
                    "%",
                    error=percent,
                    tolerance=1.0,
                    coverage=len(rows) / len(v),
                    details=dict(
                        frame=worst["frame"],
                        source=worst["source"],
                        blocked_frames=sum(rate(r) > 0.01 for r in rows),
                        blocker_pixels=dict(blockers),
                        yaw=worst["yaw"] * (1 if channel == "primary" else -1),
                    ),
                )
    seconds = round(monotonic() - tick, 2)
    book.save(folder, seconds=seconds, level=level, start=start, end=end)
    print(
        label_name,
        len(results),
        round(max((r["mouth"] or 0.0) for r in results), 4),
        seconds,
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label_name")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--start", type=int, default=1)
    cli.add_argument("--end", type=int)
    run(**vars(cli.parse_args()))
