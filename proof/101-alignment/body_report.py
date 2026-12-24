"""Report extremes without averaging away a short fault or a small patch."""

from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageDraw
from cache100 import valid, ROOT
from target import read
from archive101 import CACHE
from inspection.records import Record, contract, checksum
from plates import label, INK, BG, MUTED, AMBER, MINT


def peak(rows, score, absolute=False):
    x = [score(a) for a in rows]
    if not np.isfinite(x).all():
        raise ValueError("Check body observation")
    i = int(np.argmax(np.abs(x) if absolute else x))
    return float(x[i]), rows[i]


def chart(folder, src, rows, key):
    canvas = Image.new("RGB", (1120, 698), BG)
    d = ImageDraw.Draw(canvas)
    label(
        d,
        (24, 18),
        src["subject"] + "    /    " + src["master"] + "    ·    " + key.title(),
        25,
        INK,
        True,
    )
    label(
        d,
        (24, 56),
        "Each line follows one region of the same mesh. Time runs left to right at the recorded rate.",
        17,
        MUTED,
    )
    parts = ["torso", "pelvis", "left_thigh", "right_thigh", "left_knee", "right_knee"]
    body = [
        "left_axilla",
        "right_axilla",
        "left_hip",
        "right_hip",
        "left_knee_back",
        "right_knee_back",
    ]
    names = ["Torso", "Pelvis", "Left thigh", "Right thigh", "Left knee", "Right knee"]
    alias = [
        "L · armpit",
        "R · armpit",
        "L · hip",
        "R · hip",
        "L · knee back",
        "R · knee back",
    ]
    for column in range(2):
        x = 24 + column * 551
        label(
            d,
            (x, 103),
            ["Volume change by region", "Material compressed below ½ length"][column],
            20,
            INK,
            True,
        )
        values = np.array(
            [
                [
                    (
                        100.0 * q["regions"][k]["compressed"]
                        if column
                        else 100.0 * (q["parts"][k] / src["neutral"][k] - 1.0)
                    )
                    for q in rows
                ]
                for k in (body if column else parts)
            ]
        )
        limit = 30 if column else 24
        for i, k in enumerate(alias if column else names):
            y = 169 + i * 76
            baseline = y + 24 if column else y + 2
            label(d, (x, y - 9), k, 16, INK)
            x0 = x + 118
            width = 306
            d.line([x0, baseline, x0 + width, baseline], fill=(71, 87, 97))
            v = values[i]
            pts = np.c_[
                x0 + np.linspace(0, width, len(v)),
                baseline - np.clip(v / limit, -1.0, 1.0) * (50.0 if column else 30.0),
            ]
            brush = AMBER if column else MINT
            if len(pts) > 1:
                d.line(list(map(tuple, pts)), fill=brush, width=2)
            j = int(np.argmax(abs(v)))
            a, b = pts[j]
            d.ellipse((a - 3, b - 3, a + 3, b + 3), fill=INK)
            label(
                d,
                (x + 439, y - 17),
                f"{v[j]:+.1f}%" if not column else f"{v[j]:.1f}%",
                17,
                brush,
                True,
            )
            label(d, (x + 439, y + 7), f'F {rows[j]["frame"]}', 14, MUTED)
        label(
            d,
            (x, 614),
            [
                "Range    ±24%     ·     Negative values mean loss",
                "Range    0 to 30%     ·     Share of rest area",
            ][column],
            15,
            MUTED,
        )
    label(
        d,
        (24, 655),
        f'Frames {rows[0]["frame"]}–{rows[-1]["frame"]}     /     Dots and labels mark each extreme. Traces clip at the plot limits.',
        16,
        MUTED,
    )
    file = folder / (key + "-trace.png")
    with file.open("xb") as h:
        canvas.save(h, "PNG")
    return file.name


def build(label_name):
    root = CACHE / valid(label_name)
    src = read(root / "frames.json")
    if (src["start"], src["end"]) != (1, 145) or [
        a["frame"] for a in src["frames"]
    ] != list(range(1, 146)):
        raise ValueError("Expected complete planted take")
    folder = ROOT / "pipeline/inspection"
    sources = [
        folder / (k + ".py")
        for k in ("kinetics", "volume", "mechanics", "dynamics", "contacts")
    ]
    doc = Record(
        src["subject"],
        src["master"],
        src["asset"],
        "stress",
        "mechanics",
        contract(
            [
                *sources,
                Path(__file__),
                Path(__file__).with_name("body_motion.py"),
                ROOT / "pipeline/swept.cpp",
            ]
        ),
    )
    for key, first, last, frame in [
        ("reach", 1, 63, 43),
        ("bend", 64, 127, 100),
        ("return", 128, 145, 145),
        ("whole", 1, 145, 70),
    ]:
        rows = src["frames"][first - 1 : last]
        info = dict(
            level=src["level"],
            topology=src["topology"],
            fps=src["fps"],
            first=first,
            last=last,
            pose=[q["signature"] for q in rows],
        )
        plate = chart(root, src, rows, key)
        meta = dict(plate=plate)
        if (root / "body.mp4").exists():
            meta.update(
                plate=f"frame{frame}.jpg",
                detail=plate,
                clip="body.mp4",
                frame=frame,
                fps=src["fps"],
                duration=src["end"],
            )
        case = doc.case(key, "body", info, **meta)

        def add(
            zone,
            channel,
            unit,
            val,
            threshold,
            tolerance,
            row,
            *,
            err=None,
            offset=0,
            **detail,
        ):
            n = row["frame"] + offset
            error = abs(val) if err is None else float(err)
            doc.add(
                case,
                zone,
                channel,
                "failed" if error > threshold else "close",
                unit,
                error=float(error),
                tolerance=tolerance,
                details=dict(
                    frame=n, mesh=round(float(val), 6), flag_above=threshold, **detail
                ),
            )

        for k, r in [(k, ref) for k, ref in src["neutral"].items()] + [
            ("all", sum(src["neutral"].values()))
        ]:
            value, row = peak(
                rows,
                lambda a: 100.0
                * ((a["parts"][k] if k != "all" else a["ground"]["litres"]) / r - 1),
                True,
            )
            add(
                k,
                "volume_change",
                "%",
                value,
                7.0 if k != "all" else 3.0,
                0.5 if k != "all" else 0.18,
                row,
                rest_litres=r,
            )
        for k in ["fixed", "live", "sweep"]:
            val, row = peak(rows, lambda a: a["contacts"][k]["pairs"])
            add(
                "skin",
                k + "_pairs",
                "pairs",
                val,
                0.0,
                0.0,
                row,
                locations=row["contacts"][k]["regions"],
            )
        for side in ("left", "right"):
            for name in ("slip", "travel"):
                val, row = peak(rows, lambda a: a["ground"]["feet"][side][name])
                add(
                    side + "_sole",
                    "drift" if name == "slip" else "lift",
                    "mm",
                    val,
                    2.0,
                    0.15,
                    row,
                )
            val, row = peak(rows, lambda a: a["ground"]["feet"][side]["contact"] == 0)
            add(side + "_sole", "lost_support", "flag", val, 0.0, 0.0, row)
        val, row = peak(rows, lambda a: a["ground"]["support"] is None)
        add("balance", "absent_hull", "flag", val, 0.0, 0.0, row)
        good = [a for a in rows if a["ground"]["support"] is not None]
        if good:
            val, row = peak(good, lambda a: -a["ground"]["support"])
            add(
                "balance", "outside", "mm", max(0.0, val), 5.0, 2.0, row, margin_mm=-val
            )

        for region in rows[0]["regions"]:
            group = [(a, a["regions"][region]) for a in rows]
            for metric, crit, eps in [
                ("compressed", 5.0, 1.0),
                ("stretched", 5.0, 1.0),
                ("shrink", 0.55, 0.04),
                ("elongation", 0.85, 0.06),
                ("acceleration", 4.0, 0.6),
            ]:
                if metric == "acceleration":
                    # The centred acceleration stored at f belongs to f−1.
                    data = [
                        (a, a["regions"][region])
                        for a in src["frames"][first : last + 1]
                        if a["frame"] >= 3
                    ]
                    score = lambda d: d[1]["acceleration"] * 0.001
                    unit = "m/s²"
                else:
                    data = group
                    if metric == "shrink":
                        score = lambda d: max(0.0, 1.0 - d[1]["short"])
                    elif metric == "elongation":
                        score = lambda d: max(0.0, d[1]["long"] - 1.0)
                    else:
                        score = lambda d: 100.0 * d[1][metric]
                    unit = "×" if metric in ("shrink", "elongation") else "%"
                err, (row, stats) = peak(data, score)
                at = metric == "acceleration"
                r = src["frames"][row["frame"] - 2]["regions"][region] if at else stats
                add(
                    region,
                    metric,
                    unit,
                    err,
                    crit,
                    eps,
                    row,
                    offset=-int(at),
                    short_p03=round(r["short"], 4),
                    long_p97=round(r["long"], 4),
                    min_length=r["smallest"],
                    max_length=r["largest"],
                    motion_mm=round(r["travel"], 3),
                    signed_normal_mm=round(r["normal"], 3),
                    slide_mm=round(r["slide"], 3),
                    surface_mm2=round(r["surface"], 2),
                    anchors=r["bones"],
                )
    doc.save(
        root,
        frame_file=checksum(root / "frames.json"),
        seconds=src["seconds"],
        failed=src["failed"],
    )
    print(label_name, len(doc.cases), len(doc.rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label_name", nargs="+")
    for item in cli.parse_args().label_name:
        build(item)
