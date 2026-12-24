"""Publish synchronized shape, gesture and whole-body interference measurements."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from target import read
from cache100 import valid, ROOT
from archive101 import CACHE
from inspection.records import Record, contract
from plates import label, INK, BG, MINT, AMBER, MUTED

REGIONS = (
    "chin",
    "mandible.R",
    "neck.R",
    "masseter.R",
    "lip.R",
    "tongue",
    "forehead.R",
    "brow.R",
    "malar.R",
    "lid.R",
    "eye",
    "teeth",
)
RIGID = ("teeth", "iris", "pupil", "eye")


def plot(src, rows, folder, key):
    img = Image.new("RGB", (1220, 690), BG)
    b = ImageDraw.Draw(img)
    label(
        b,
        (20, 15),
        f"{src['subject']}   /   {key.title()}    ·    Expression change during movement",
        24,
        INK,
        True,
    )
    label(
        b,
        (20, 58),
        "Interaction at a material point    =    expression on a moving body    −    expression on the resting body. Both use head coordinates.",
        17,
        MUTED,
    )
    for i, k in enumerate(REGIONS):
        col = i // 6
        x = 24 + col * 593
        y = 114 + (i % 6) * 85
        v = np.array([[q["regions"][k]["peak"], q["regions"][k]["p95"]] for q in rows])
        bound = max(0.1, np.ceil(v.max() * 10) / 10.0)
        x0 = x + 130
        f = np.linspace(x0, x + 445, len(v))
        b.line([x0, y + 54, x + 445, y + 54], fill=(68, 84, 93))
        b.line([x0, y, x + 445, y], fill=(40, 55, 63))
        for index, color in enumerate((AMBER, MINT)):
            line = np.column_stack([f, y + 54.0 - 54.0 * v[:, index] / bound])
            b.line(list(map(tuple, line)), fill=color, width=2)
        m = int(v[:, 0].argmax())
        label(b, (x, y + 5), k.replace("_", " ").title(), 16, INK, True)
        label(b, (x, y + 32), f"{bound:.1f} mm scale", 14, MUTED)
        label(b, (x + 462, y + 4), f"{v[m,0]:.4f} mm", 16, AMBER, True)
        label(b, (x + 462, y + 31), f"Frame {rows[m]['frame']}", 15, MUTED)
    label(
        b,
        (20, 624),
        f"Frames {rows[0]['frame']} to {rows[-1]['frame']}     /     Peak difference",
        17,
        AMBER,
        True,
    )
    label(b, (354, 624), "Area-weighted 95th percentile", 17, MINT, True)
    label(
        b,
        (20, 654),
        "The shape may be intended. Check the same place in the photographs and in neighbouring frames before changing the rig.",
        16,
        MUTED,
    )
    name = key + "-trace.png"
    img.save(folder / name)
    return name


def report(label_name):
    folder = CACHE / valid(label_name)
    src = read(folder / "interactions.json")
    if (folder / "report.json").exists():
        raise FileExistsError(label_name)
    if (
        src["start"] != 1
        or src["end"] != 145
        or [q["frame"] for q in src["frames"]] != list(range(1, 146))
    ):
        raise ValueError("Check whole take")
    study = Path(__file__).parent
    rules = contract(
        [
            Path(__file__),
            *[study / (k + ".py") for k in ("combined", "interaction", "passage")],
            *[
                ROOT / "pipeline/inspection" / (k + ".py")
                for k in ("coupling", "contacts", "regions", "kinetics")
            ],
            ROOT / "pipeline/swept.cpp",
        ]
    )
    doc = Record(
        src["subject"], src["master"], src["asset"], "stress", "interactions", rules
    )
    for key, a, b, frame in (
        ("reach", 1, 57, 47),
        ("bend", 58, 110, 95),
        ("return", 111, 145, 120),
        ("whole", 1, 145, 25),
    ):
        rows = src["frames"][a - 1 : b]
        inputs = dict(
            score=src["delivery"],
            first=a,
            last=b,
            level=src["level"],
            fps=src["fps"],
            body=[q["rig"] for q in rows],
        )
        plate = plot(src, rows, folder, key)
        meta = dict(plate=plate)
        if (folder / "paired.mp4").exists():
            meta.update(
                plate=f"frame{frame}.jpg",
                detail=plate,
                clip="paired.mp4",
                frame=frame,
                duration=src["end"],
                fps=src["fps"],
            )
        case = doc.case(key, "body", inputs, **meta)
        for zone in sorted(rows[0]["regions"]):
            rigid = zone in RIGID
            for channel, threshold, tolerance in (
                ("peak", 0.012 if rigid else 0.12, 0.012),
                ("p95", 0.007 if rigid else 0.075, 0.008),
            ):
                worst = max(rows, key=lambda x: x["regions"][zone][channel])
                stats = worst["regions"][zone].copy()
                value = stats[channel]
                details = dict(
                    stats,
                    isolated_rms=stats["source"],
                    combined_rms=stats["response"],
                    frame=worst["frame"],
                    action=worst["action"],
                )
                # Large effects on the skin merit inspection. Only the
                # rigid assemblies have a near-zero invariance requirement.
                status = (
                    "close" if value <= threshold else "failed" if rigid else "inspect"
                )
                doc.add(
                    case,
                    zone,
                    channel,
                    status,
                    "mm",
                    error=value,
                    tolerance=tolerance,
                    details=details,
                )
        for tag in ("fixed", "live", "interval", "channel_error", "eye_error"):

            def value(r):
                return (
                    r[tag]
                    if tag.endswith("_error")
                    else r["contacts"].get(tag, {}).get("count", 0)
                )

            worst = max(rows, key=value)
            e = value(worst)
            tolerance = {"eye_error": 2.0e-6, "channel_error": 1.0e-5}.get(tag, 0.0)
            doc.add(
                case,
                "delivery",
                tag,
                "failed" if e > tolerance else "close",
                "ratio" if tolerance else "pairs",
                error=e,
                tolerance=tolerance,
                details=dict(
                    frame=worst["frame"],
                    action=worst["action"],
                    contacts=worst["contacts"].get(tag),
                ),
            )
    doc.save(folder, level=src["level"], time=src["seconds"])
    print(label_name, len(doc.cases), len(doc.rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label_name")
    report(**vars(cli.parse_args()))
