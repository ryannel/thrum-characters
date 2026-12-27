"""Find non-uniform window rows on narrow canal houses. Keep the evidence for every edit."""

import argparse
from collections import Counter
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from . import seams
from .plan import MIN_CANAL_WIDTH
from .detect import rects, MIN_SCORE
from .estimate import cluster
from .party import paint
from .propose import sketch, NAMES
from .scan import evidence
from ..addresses import read
from ..credits import fields
from ....receipts import atomic_write_json


def r(value):
    return round(float(value), 3)


def prune(row, spacing):
    """Deduplicate nested lights and panes detected separately inside one sash."""
    kept = []
    for item in sorted(row, key=lambda v: v[4] * min(v[3], 2.65) ** 0.58, reverse=True):
        if all(
            abs(item[0] - k[0]) >= max(spacing, (item[2] + k[2]) * 0.44) for k in kept
        ):
            kept.append(item)
    return np.array(sorted(kept, key=lambda v: v[0]))


def levels(boxes, width):
    """Allow a narrower pitch in the attic and different bay counts on each floor."""
    x, z, w, h, score = boxes.T
    valid = (
        (z > 5.25)
        & (z < 21)
        & (score > 0.225)
        & (w > 0.38)
        & (w < 2.2)
        & (h > 0.78)
        & (h < 3.36)
        & (x > 0.21)
        & (x < width - 0.21)
    )
    rows = []
    attic = None
    for g in cluster(boxes[valid]):
        best = prune(g, 0.77 if rows else 1.075)
        if np.max(best[:, 4]) < 0.38 or np.median(best[:, 3]) < 0.99:
            continue
        center = float(np.median(best[:, 1]))
        dz = center - (np.median(rows[-1][:, 1]) if rows else 0)
        if rows and (dz < 1.78 or dz > 5.4):
            continue
        if not rows and center > 9.6:
            break
        if len(best) == 1:
            if (
                rows
                and abs(best[0, 0] - width * 0.5) < width * 0.245
                and best[0, 4] >= 0.39
            ):
                attic = best[0]
                break
            continue
        if len(rows) >= 5:
            break
        rows.append(best)
    if not rows:
        raise ValueError("Mark the first window row")
    return rows, attic


def align(rows, width):
    result = []
    prev = 3.45
    for i, group in enumerate(rows):
        # Do not drag a narrower top tier onto the grid of the storey below it.
        siblings = [
            g[:, 0]
            for g in rows
            if len(g) == len(group) and np.max(np.abs(g[:, 0] - group[:, 0])) < 0.42
        ]
        axis = np.median(siblings, axis=0)
        pitch = min((width - 0.25) / len(group), np.min(np.diff(axis)))
        w = min(np.median(group[:, 2]), pitch - 0.218)
        margin = max(0.57 if i == 0 else 0.19, w * 0.5 + 0.177)
        axis = np.interp(
            axis,
            [axis[0], axis[-1]],
            [max(axis[0], margin), min(axis[-1], width - margin)],
        )
        if i == 0 and min(np.diff(axis)) < 1.11:
            step = (width - 2 * margin) / (len(axis) - 1)
            if step < 1.11:
                raise ValueError("Separate the sashes over the entrance")
            axis = np.linspace(margin, width - margin, len(axis))
        w = min(w, min(np.diff(axis)) - 0.19)
        z = np.median(group[:, 1])
        h = min(2.78, np.median(group[:, 3]), 2 * (z - prev - 0.212))
        if h < 0.79 or w < 0.45:
            raise ValueError("Check the clearance around a sash")
        result.append(
            dict(x=[r(x) for x in axis], bottom=r(z - h * 0.5), width=r(w), height=r(h))
        )
        prev = z + h * 0.5
    return result


def estimate(boxes, width, colour, i):
    groups, attic = levels(boxes, width)
    rows = align(groups, width)
    row = rows[-1]
    eave = r(row["bottom"] + row["height"] + 0.55)
    data = dict(rows=rows, eave=eave, crown="cornice", attic=None, apex=None)
    if attic is not None:
        x, z, w, h, q = attic
        h = r(np.clip(h, 0.84, 1.91))
        bottom = r(max(z - h * 0.5, eave + 0.154))
        x = r(np.clip(x, 0.36 * width, 0.64 * width))
        w = r(min(w, 1.37, 0.38 * min(x, width - x) * 2 - 0.18))
        if w >= 0.45:
            data.update(
                crown="bell",
                attic=[x, bottom, w, h],
                apex=r(max(eave + 3, bottom + h + 1.83)),
            )
    # Surface, raised doorstep, inferred depth and decoration are design hypotheses.
    tint = (
        (np.power(colour[::-1].astype(float) / 255, 0.95) * [296, 297, 321] + 6)
        .clip(22, 245)
        .astype(int)
    )
    door = (0, len(rows[0]["x"]) - 1)[i % 2]
    choices = dict(
        wall="".join("%02x" % v for v in tint),
        frame="Ivory",
        coat="brick",
        door=door,
        stoop=3 + i % 3,
        flowers=("single", "none", "none", "row")[i % 4],
        depth=r(11.25 + ((i * 137) % 57) / 20),
    )
    return dict(**data, **choices)


def boxes_for(segments, index, detections):
    x, y = segments[index : index + 2]
    local = detections[(detections[:, 0] > x) & (detections[:, 0] < y)].copy()
    local[:, 0] -= x
    return local


def observations(name, floors, attic, boxes):
    """One detection cannot justify more than one opening, including after correction."""
    candidates = []
    entries = []
    rows = list(floors) + ([[attic]] if attic else [])
    for level, row in enumerate(rows, 1):
        for bay, box in enumerate(row, 1):
            x, b, w, h = box
            c = np.abs(boxes[:, 0] - x)
            z = np.abs(boxes[:, 1] - b - h * 0.5)
            cost = (
                c
                + z
                + 0.25 * (np.abs(boxes[:, 2] - w) + np.abs(boxes[:, 3] - h))
                - 0.23 * boxes[:, 4]
            )
            for j in np.nonzero(
                (c < min(0.63, w * 0.61))
                & (z < min(0.75, h * 0.44))
                & (boxes[:, 4] > 0.18)
            )[0]:
                candidates.append((cost[j], len(entries), int(j)))
            entries.append(
                dict(
                    lot=name,
                    bay=bay,
                    level=level,
                    box=box,
                    state="inferred",
                    flags=["unseen"],
                    attic=level > len(floors),
                )
            )
    used = set()
    for _, k, j in sorted(candidates):
        pt = entries[k]
        if j in used or "score" in pt:
            continue
        used.add(j)
        x, z, w, h, score = boxes[j]
        flags = []
        measured = [r(x), r(z - h * 0.5), r(w), r(h)]
        if score < MIN_SCORE:
            flags.append("low score")
        if max(abs(a - b) for a, b in zip(pt["box"], measured, strict=True)) > 0.25:
            flags.append("fit over 25 cm")
        pt.update(
            state="review" if flags else "observed",
            score=r(score),
            measurement=measured,
            flags=flags,
        )
    return entries


def recipe(item, width, i):
    name = f"H{i + 1:02}"
    rows = item["rows"]
    floors = [
        [[r(x), r(row["bottom"]), r(row["width"]), r(row["height"])] for x in row["x"]]
        for row in rows
    ]
    attic = list(map(r, item["attic"])) if item["attic"] else None
    cap = None
    if item["crown"] != "cornice":
        x = attic[0] if attic else r(width * 0.5)
        cap = dict(center=x, span=r(2 * min(x, width - x) - 0.08), apex=r(item["apex"]))
    data = dict(
        id=name,
        width=width,
        floors=floors,
        eave=r(item["eave"]),
        gable=cap,
        attic=attic,
        dormers=[],
        crown=item["crown"],
    )
    style = dict(
        depth=r(item["depth"]),
        label=NAMES[i % len(NAMES)],
        trade=("Inn", "Bistro", "Baker", "Cafe")[(i + i // 4) % 4],
        **{k: item[k] for k in ("frame", "wall", "coat", "door", "stoop", "flowers")},
    )
    return data, style


def divisions(points, length):
    cuts = list(map(r, points))
    if (
        len(cuts) < 2
        or cuts[0] != 0
        or cuts[-1] != r(length)
        or any(not math.isfinite(x) for x in points)
        or any(not MIN_CANAL_WIDTH <= r(b - a) <= 22 for a, b in zip(cuts, cuts[1:]))
    ):
        raise ValueError("Review the end points and widths of the canal houses")
    return cuts


def weak_front(points):
    """Stop a supplied count producing a plausible row from uninformative pixels."""
    if not points or all(p["state"] != "observed" for p in points):
        return "No well-supported upper window. Check the projection or supply another view."
    if sum(p["state"] == "inferred" for p in points) * 3 > len(points):
        return "Over a third of the openings lack edge support. Review the wall and its scale."
    return None


def trace(scan, out, guide=None):
    start = perf_counter()
    record, plate, image, raw = evidence(scan)
    windows = rects(raw.reshape(-1, 5), plate)
    ruled = record.get("method") == "edge grid"
    auto, candidates = (
        (record["divisions"], [])
        if ruled and "divisions" in record
        else seams.split(image, plate, windows)
    )
    edit = read(guide) if guide else dict(scan=record["key"])
    if edit.get("scan") != record["key"] or set(edit) - {
        "scan",
        "cuts",
        "houses",
        "decisions",
    }:
        raise ValueError("This guide does not belong to this scan")
    cuts = divisions(edit.get("cuts", auto), plate.span)
    colours = paint(image, plate, windows, cuts)
    kit = {"kit": record["kit"]} if record.get("kit") else {}
    houses = {}
    issues = []
    looks = []
    lots = []
    observed = []
    names = {f"H{i + 1:02}" for i in range(len(cuts) - 1)}
    if set(edit.get("houses", {})) - names:
        raise ValueError("Unknown address in guide")
    decisions = edit.get("decisions", {})
    if (
        not isinstance(decisions, dict)
        or set(decisions) - names
        or any(
            not isinstance(v, str)
            or not v.strip()
            or len(v) > 480
            or k not in edit.get("houses", {})
            for k, v in decisions.items()
        )
    ):
        raise ValueError("Provide a short review note for each accepted draft")
    warnings = []
    from .plan import plans

    for i, (a, b, colour) in enumerate(zip(cuts[:-1], cuts[1:], colours, strict=True)):
        name = f"H{i + 1:02}"
        width = r(b - a)
        boxes = boxes_for(cuts, i, windows)
        overrides = edit.get("houses", {}).get(name, {})
        try:
            item = estimate(boxes, width, colour, i)
        except ValueError:
            item = dict(
                rows=[],
                eave=None,
                crown="cornice",
                attic=None,
                apex=None,
                door=0,
                frame="Ivory",
                wall="753b31",
                depth=13.0,
                stoop=4,
                flowers="none",
                coat="brick",
            )
        if kit.get("kit") == "georgian":
            item.update(
                door=(
                    len(item["rows"][0]["x"]) - 1 if i % 2 == 0 and item["rows"] else 0
                ),
                flowers="none",
                stoop=3,
            )
        if set(overrides) - set(item):
            raise ValueError(f"Unknown controls in {name}")
        houses[name] = item | overrides
        try:
            if not houses[name]["rows"]:
                raise ValueError("Mark the first window row")
            data, style = recipe(houses[name], width, i)
            if kit.get("kit") == "georgian":
                style["label"] = str(i + 1)
            plans(dict(lots=[data], length=width), dict(lots=[style], **kit))
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            issues.append(dict(id=name, extent=[a, b], reason=str(exc)))
            continue
        lots.append(data)
        looks.append(style)
        points = observations(name, data["floors"], data["attic"], boxes)
        observed.extend(points)
        if ruled and (reason := weak_front(points)):
            warning = dict(id=name, extent=[a, b], reason=reason)
            if name in decisions:
                warnings.append(dict(**warning, decision=decisions[name]))
            else:
                issues.append(warning)

    out.mkdir(exist_ok=True, parents=True)
    layout = dict(
        family="harbour",
        canal=True,
        source_sha256=record["digest"],
        scan=record["key"],
        scale_basis=record["controls"]["scale_basis"],
        count=len(cuts) - 1,
        length=plate.span,
        cuts=cuts,
        lots=lots,
        openings=observed,
        issues=issues,
        **fields(record["controls"]),
    )
    if ruled:
        layout.update(
            method="edge grid",
            continuous=record.get("continuous", False),
            annotations_sha256=record.get("rules_sha256"),
            projection=record.get("convergence", {}),
            reviewed=warnings,
            input_scope="Marked divisions and upper bay counts. Rectangles fitted to image edges.",
        )
    if decisions:
        layout["decisions"] = decisions
    atomic_write_json(out / "layout.json", layout)
    atomic_write_json(out / "style.json", dict(lots=looks, **kit))
    atomic_write_json(
        out / "guide.json",
        dict(
            scan=record["key"],
            cuts=cuts,
            houses=houses,
            **({"decisions": decisions} if decisions else {}),
        ),
    )
    sketch(image, plate, cuts, observed, lots, issues, out / "grid.png")
    report = dict(
        count=len(lots),
        intervals=len(cuts) - 1,
        openings=len(observed),
        attics=sum(int(p["attic"]) for p in observed),
        states=Counter(p["state"] for p in observed),
        issues=issues,
        edits=edit if guide else {},
        analysis_s=record["seconds"],
        fit_s=perf_counter() - start,
    )
    atomic_write_json(
        out / "report.json", dict(**report, auto_cuts=auto, peaks=candidates)
    )
    return {k: v for k, v in report.items() if k != "edits"}


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("scan", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("--guide", type=Path)
    print(trace(**vars(args.parse_args())))
