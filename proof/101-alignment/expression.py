"""Audit pose pairs across the entire head, with independent registration and support."""

import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from cache100 import ROOT, valid, read, verify
from target import HOME, SUBJECT
from registered import pairs, performance, evaluate
from face_angles import bearings, recorded
from rotation_set import name
from inspection.score import zones, rounded
from inspection.records import Record, contract, signature, ALERT
from inspection.flow import texture_motion, material, track_report
from plates import plate

HERE = Path(__file__).resolve().parent
CACHE = ROOT / ".cache/review101"
LIB = ROOT / "pipeline/inspection"


def record_pair(book, case, pair, pose, frames, m):
    scores = zones(pair.regions, m, pair.plane.step)
    try:
        tracks = texture_motion(pair.rest, pair.live, pair.plane.step)
    except ValueError as exc:
        if str(exc) not in ("No visible texture", "Insufficient reversible tracks"):
            raise
        track = {}
        book.cases[case]["lost_tracks"] = str(exc)
    else:
        delta, ok = material(
            pair.camera,
            pair.plane,
            pose.tri,
            *frames,
            (pose.neutral, pose.action),
            tracks,
        )
        track = track_report(pair.regions, tracks, delta, ok, pair.plane.step)
    for k, z in scores.items():
        coverage = z["coverage"]
        for field, unit, tol in [("turn_deg", "deg", 1.25), ("range_mm", "mm", 0.7)]:
            attrs = {t: z[t] for t in ("area", "mesh_coverage", "source_coverage")}
            vals = z.get(field, {})
            book.add(
                case,
                k,
                field,
                vals.get("status", "insufficient"),
                unit,
                error=vals.get("median_error"),
                tolerance=tol,
                coverage=coverage,
                details=vals,
                **attrs,
            )
        book.add(
            case,
            k,
            "rest_angle",
            (
                "insufficient"
                if "rest_angle" not in z
                else "failed" if z["rest_angle"] > 16.0 else "inspect"
            ),
            "deg",
            error=z.get("rest_angle"),
            tolerance=1.5,
            coverage=coverage,
        )
        v = track.get(k, {})
        book.add(
            case,
            k,
            "movement",
            v.get("status", "insufficient"),
            "mm",
            error=v.get("median_error"),
            tolerance=0.8,
            coverage=rounded(v.get("visible", 0) / max(v.get("detected", 0), 1)),
            details=v,
        )
    book.cases[case].update(
        anchor_mad=list(map(rounded, m["anchor_mad"])),
        source_offset=list(map(rounded, m["offsets"])),
    )


def audit(master, label, actions, level, records, split, views, width):
    started = monotonic()
    out = CACHE / valid(label)
    out.mkdir(exist_ok=False, parents=True)
    spec, data, cams = recorded(records)
    rules = contract(
        [HERE / "registered.py", Path(__file__)]
        + [
            LIB / (f + ".py")
            for f in (
                "regions",
                "plane",
                "projection",
                "score",
                "flow",
                "measure",
                "records",
            )
        ]
    )
    book = None
    check = split == "reserved"
    for k, pose in performance(master, actions, level):
        if book is None:
            book = Record(SUBJECT.home.name, master, pose.sha, split, "face", rules)
        subset = list(bearings(k, views, check))
        if not subset:
            raise ValueError(f"No {split} camera for {k}")
        for pair in pairs(k, records, reserve=check, angles=views, width=width):
            n = pair.bearing
            row = {i: v for i, v in pair.row.items() if i != "seconds"}
            case = book.case(
                k,
                n,
                dict(record=row, level=level, width=width),
                recipe=signature(pose.recipe),
                residual_mm=rounded(row["residual_px"][0] * row["pitch"]),
                pitch=rounded(pair.plane.step),
            )
            frames, m = evaluate(pair, pose)
            record_pair(book, case, pair, pose, frames, m)
            path = out / (k + "_" + n + ".jpg")
            plate(pair, frames, m, SUBJECT.stem, master).save(
                path, quality=94, subsampling=0
            )
            book.cases[case]["plate"] = path.name
            subset.remove(n)
            print(case, round(monotonic() - started, 1), flush=True)
        for n in subset:
            d = (
                HOME
                / records
                / ("reserve" if check else "training")
                / (name(k, n) + ".json")
            )
            row = read(d)
            reason = row["rejected"]
            case = book.case(
                k,
                n,
                dict(source=row["sha"], neutral=row["parent"], rejected=reason),
                rejected=reason,
            )
            book.add(case, "registration", "camera", "rejected", "mm", coverage=0.0)
    elapsed = round(monotonic() - started, 2)
    result = book.save(out, level=level, seconds=elapsed, width=width)
    print(
        master,
        len(book.cases),
        sum(v["status"] in ALERT for v in book.rows.values()),
        elapsed,
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--master", required=True)
    cli.add_argument("--label", required=True)
    cli.add_argument("--actions", nargs="+", default=["smile", "aa"])
    cli.add_argument("--views", nargs="+")
    cli.add_argument("--level", type=int, choices=range(5), default=1)
    cli.add_argument("--width", type=int, default=608)
    cli.add_argument("--records", default="angles")
    cli.add_argument("--split", choices=("fit", "reserved"), default="fit")
    audit(**vars(cli.parse_args()))
