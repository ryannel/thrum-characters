"""Make failures and tradeoffs visible, side by side for a whole batch.

Read only the native measurements and the two exports' local curvature
records. No fit parameters, local camera changes, or identity rules. The
curvature windows flag what to inspect. They do not decide likeness.
"""

import argparse
import csv
from pathlib import Path
from assessment import read
from turn_compare import paired, same

METRICS = ("depth", "local", "fine", "angle")
LOOK = {
    "front": "Front",
    "left45": "Left ¾",
    "left": "Left",
    "left135": "Left rear",
    "rear": "Back",
    "right135": "Right rear",
    "right": "Right",
    "right45": "Right ¾",
    "above": "Crown",
    "below": "Under jaw",
}


def records(directory):
    manifest = read(directory / "exports.json")
    rows = {}
    with (directory / "per-view.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            if int(record["stage"]) != 10:
                continue
            block = rows.setdefault(record["person"], {})
            k = record["view"]
            same(k not in block, "Duplicate camera")
            block[k] = record
    same(manifest.keys() == rows.keys(), "Missing subjects")
    return manifest, rows


def verify(meta, report, rows):
    entries = [s for s in meta["surfaces"] if s["stage"] == 10]
    same(len(entries) == 1, "Ambiguous ten-view surface")
    s = entries[0]
    same(
        set(report["views"])
        == set(rows)
        == set(meta["views"])
        == set(LOOK)
        == set(s["used"]),
        "Missing camera",
    )
    same(meta["sheet"] == report["sheet"] and report["stage"] == 10, "Different source")
    for key in ("solver", "export", "calibration"):
        same(s[key] == report[key], "Different " + key)
    same(s["glb"]["sha256"] == report["glb"], "Different GLB")
    for row in rows.values():
        same(
            row["export"] == s["export"] and row["person"] == report["person"],
            "Different per-view mesh",
        )
        same(
            int(row["hit"]) + int(row["missing"]) == int(row["domain"]),
            "Unaccounted domain",
        )
        for field in METRICS:
            size = int(row[field + "_valid"])
            missing = int(row[field + "_missing"])
            covered = int(row[field + "_covered"])
            good = int(row[field + "_agreeing"])
            same(
                size == missing + covered and 0 <= good <= covered <= size and size > 0,
                "Unaccounted pixels",
            )
            same(
                abs(good / size - float(row[field + "_within"])) < 1.0e-9,
                "Invalid denominator",
            )
    return s


def compare_meta(a, b):
    for k in ("sheet", "portrait", "review", "views", "comparison", "limits"):
        same(a[k] == b[k], "Input or evaluator changed for " + k)


def percentage(a):
    return f"{100 * float(a):.2f}"


def change(a, b):
    return f"{100 * (float(b) - float(a)):+.2f}"


def row(fields):
    return "| " + " | ".join(map(str, fields)) + " |"


def table(headers):
    return [row(headers), row(["---"] * len(headers))]


def view_report(old, new):
    result = table(
        [
            "View",
            "Coverage %",
            "Missing",
            "Extra",
            "Depth %",
            "Local %",
            "Fine %",
            "Normals %",
            "All pixels",
        ]
    )
    for k, caption in LOOK.items():
        a, b = old[k], new[k]
        stats = []
        passes = True
        for field in METRICS:
            for suffix in ("valid", "tolerance"):
                name = field + "_" + suffix
                same(a[name] == b[name], "Different comparison limits or mask")
            key = field + "_within"
            stats.append(percentage(b[key]) + " (" + change(a[key], b[key]) + ")")
            passes &= int(b[field + "_agreeing"]) == int(b[field + "_valid"])
        result.append(
            row(
                [
                    caption,
                    percentage(b["coverage"])
                    + " ("
                    + change(a["coverage"], b["coverage"])
                    + ")",
                    b["missing"],
                    b["spill"],
                    *stats,
                    "Yes" if passes else "No",
                ]
            )
        )
    return result


def lateral_report(rows):
    report = table(
        [
            "View",
            "Band",
            "Normal °",
            "Depth mm",
            "Coverage %",
            "Outline spill px",
            "Extra °",
            "Lost °",
            "Within %",
            "Missing neighbourhood px",
        ]
    )
    for record in rows:
        k = record["camera"]
        region = record["window"]
        if region == "all" or k not in {
            "left45",
            "left",
            "left135",
            "right45",
            "right",
            "right135",
        }:
            continue

        def pair(key, scale=1, fmt=".1f"):
            def fmt_one(value):
                return format(value * scale, fmt) if value is not None else "–"

            return " → ".join(
                fmt_one(record[key + phase]) for phase in ("Before", "After")
            )

        report.append(
            row(
                [
                    LOOK[k],
                    region.split("-")[-1],
                    pair("normalP50"),
                    pair("depthP50"),
                    pair("covered", 100, ".2f"),
                    pair("outside", 1, "d"),
                    pair("peakExtra"),
                    pair("peakLost"),
                    pair("turnWithin", 100),
                    pair("missedTurns", 1, "d"),
                ]
            )
        )
    return report


def create(people, before, after, before_turns, after_turns, output):
    prior, old = records(before)
    final, new = records(after)
    same(
        bool(people) and set(people) == set(new) and len(people) == len(new),
        "Incomplete batch",
    )
    solvers = set()
    lines = [
        "# Matched export review",
        "",
        "Each row uses the same source, camera, scale, valid pixels and limits for both meshes. "
        "Parentheses give the change in percentage points from the earlier surface. "
        "Each valid pixel stays in the denominator, even where the new surface has disappeared. "
        "The last column requires every valid pixel to agree for depth, both relief scales and normals.",
        "",
        "Lateral tables show the earlier result and the new one. Normals and depth are median absolute errors on shared pixels. "
        "Extra and lost show the strongest patch of excess or missing curvature in degrees. "
        "Within counts all source neighbourhoods, including failures from missing coverage. "
        "Top and bottom are fixed subregions. A lower peak can accompany lost shape elsewhere.",
        "",
    ]
    for name in people:
        a, b = prior[name], final[name]
        compare_meta(a, b)
        left, right = [
            read(folder / (name + "-10-turns.json"))
            for folder in (before_turns, after_turns)
        ]
        same(left["person"] == right["person"] == name, "Wrong subject")
        m = verify(a, left, old[name])
        n = verify(b, right, new[name])
        solvers.add((m["solver"], n["solver"]))
        matched = list(paired(left, right))
        lines += [
            f"## {name.capitalize()}",
            "",
            f"Sheet `{a['sheet'][:16]}` · Earlier `{m['export']}` · New `{n['export']}`",
            "",
            *view_report(old[name], new[name]),
            "",
            "### Side views",
            "",
            *lateral_report(matched),
            "",
        ]
    same(len(solvers) == 1, "More than one recipe was used within a batch")
    previous, latest = next(iter(solvers))
    lines.insert(
        2, f"Shared recipe `{previous}` → `{latest}` across {len(people)} subjects.\n"
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text("\n".join(lines))
    print("Matched", len(people) * len(LOOK), "views", previous, latest, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("people", nargs="+")
    for option in ("before", "after", "before-turns", "after-turns", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    create(**vars(parser.parse_args()))
