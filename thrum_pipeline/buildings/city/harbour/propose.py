"""Estimate party walls, repeat counts, opening boxes and palette from cached evidence."""

from pathlib import Path
from collections import Counter
import argparse
from time import perf_counter
import cv2
from .estimate import building
from .detect import rects
from .party import split, paint
from .scan import evidence
from ..credits import fields
from ....receipts import atomic_write_json

NAMES = (
    "TIDE  TABLE",
    "THE  COMPASS",
    "SEA  SALT",
    "LITTLE  STAR",
    "PORT  HOUSE",
    "SAND  AND  SKY",
    "NORTH  PIER",
    "THE  NET  LOFT",
    "CLIPPER",
    "SOUND  VIEW",
    "ANCHOR",
    "LANTERN",
    "MOORING",
    "RED  SAIL",
    "STERN",
    "CAPTAIN",
    "JETTY",
    "BOATYARD",
    "SALVAGE",
    "COAST",
)


def sketch(image, plate, cuts, openings, lots, issues, out):
    frame = image.copy()
    ppm = plate.ppm
    palette = dict(
        observed=(95, 245, 73), review=(22, 177, 255), inferred=(249, 115, 234)
    )

    def point(x, z):
        return round(x * ppm), round((plate.top - z) * ppm)

    def line(a, b, colour, t=3):
        cv2.line(frame, point(*a), point(*b), colour, t, cv2.LINE_AA)

    for start, end, idx in zip(cuts, cuts[1:], range(len(cuts) - 1)):
        color = (243, 255, 255)
        name = f"H{idx + 1:02}"
        left = point(start, plate.top)[0]
        right = point(end, plate.top)[0]
        line((start, plate.top), (start, 0), color, 4)
        wall = next((v for v in lots if v["id"] == name), None)
        if wall:
            h = wall["eave"]
            line((start, h), (end, h), color)
            if wall["gable"]:
                g = wall["gable"]
                x = start + g["center"]
                for sign in (-1, 1):
                    line((x + sign * g["span"] * 0.5, h), (x, g["apex"]), color)
            label = f"{name}   {1 + len(wall['floors'])}F   {sum(map(len, wall['floors']))}W"
        else:
            label = f"{name}   ?"
            color = (106, 129, 255)
        cv2.rectangle(frame, (left + 3, 0), (right - 3, 60), (50, 40, 28), -1)
        cv2.putText(
            frame,
            label,
            (left + 16, 40),
            cv2.FONT_HERSHEY_DUPLEX,
            min(0.86, (right - left - 30) / 284),
            color,
            2,
            cv2.LINE_AA,
        )
    for pt in openings:
        x, z, w, h = pt["box"]
        x += cuts[int(pt["lot"][1:]) - 1]
        cv2.rectangle(
            frame,
            point(x - w * 0.5, z + h),
            point(x + w * 0.5, z),
            palette[pt["state"]],
            4,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(out), frame)


def propose(scan, out):
    began = perf_counter()
    record, plate, image, raw = evidence(scan)
    windows = rects(raw, plate)
    cuts, peaks = split(image, plate, windows)
    colours = paint(image, plate, windows, cuts)
    observations = []
    issues = []
    lots = []
    looks = []
    for i, (a, b, c) in enumerate(zip(cuts[:-1], cuts[1:], colours, strict=True)):
        name = f"H{i + 1:02}"
        try:
            lot, style, points = building(image, plate, windows, c, a, b, name)
        except ValueError as exc:
            issues.append(dict(id=name, extent=[a, b], reason=str(exc)))
            continue
        observations.extend(points)
        lots.append(lot)
        looks.append(
            dict(
                **style,
                depth=round(11.25 + ((i * 137) % 57) / 20, 2),
                label=NAMES[i % len(NAMES)],
                trade=("Inn", "Bistro", "Baker", "Cafe")[(i + i // 4) % 4],
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    layout = dict(
        family="harbour",
        source_sha256=record["digest"],
        scan=record["key"],
        scale_basis=record["controls"]["scale_basis"],
        count=len(cuts) - 1,
        length=plate.span,
        cuts=cuts,
        lots=lots,
        openings=observations,
        issues=issues,
        **fields(record["controls"]),
    )
    atomic_write_json(out / "layout.json", layout)
    atomic_write_json(out / "style.json", dict(lots=looks))
    sketch(image, plate, cuts, observations, lots, issues, out / "grid.png")
    report = dict(
        count=len(lots),
        intervals=len(cuts) - 1,
        openings=len(observations),
        states=Counter(p["state"] for p in observations),
        issues=issues,
        roof_dormers=sum(len(lot["dormers"]) for lot in lots),
        gables=sum(bool(lot["gable"]) for lot in lots),
        analysis_s=record["seconds"],
        fit_s=perf_counter() - began,
    )
    atomic_write_json(
        out / "report.json",
        dict(
            report,
            peaks=peaks,
            needs_review=[p for p in observations if p["state"] != "observed"],
        ),
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan", type=Path)
    p.add_argument("out", type=Path)
    print(propose(**vars(p.parse_args())))
