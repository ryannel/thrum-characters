"""Compare verified exports in fixed sensor windows. Never pool cameras."""

import argparse
import csv
import json
from pathlib import Path


def same(ok, reason):
    if not ok:
        raise ValueError(reason)


def measures(item, span_px):
    t = item["turns"]
    seen = t["reference"] - t["missing"]
    count = seen - t["extraAreaPx"] - t["lostAreaPx"]
    same(0 <= count <= seen <= t["reference"], "Invalid turn counts")
    same(item["domain"] == item["hits"] + item["uncovered"], "Incomplete coverage")

    def fraction(a, b):
        return a / b if b else None

    def percentile(key, index):
        value = item[key]["absoluteP50P95"]
        return value[index] if value else None

    width = 2 * max(1, round(0.08 * span_px)) + 1
    return dict(
        depthP50=percentile("depth", 0),
        depthP95=percentile("depth", 1),
        normalP50=percentile("normal", 0),
        normalP95=percentile("normal", 1),
        depthWithin=item["depth"]["fraction"],
        normalWithin=item["normal"]["fraction"],
        covered=fraction(item["hits"], item["domain"]),
        outside=item["spill"],
        turnWithin=fraction(count, t["reference"]),
        missedTurns=t["missing"],
        extra=t["extraAreaPx"],
        lost=t["lostAreaPx"],
        peakExtra=t["extraPeak"]["mass"] / width**2,
        peakLost=t["lostPeak"]["mass"] / width**2,
    )


def paired(a, b, *, consecutive=False):
    if consecutive:
        same(a["stage"] + 1 == b["stage"], "Non-consecutive stages")
        same(a["solver"] == b["solver"], "Different history solvers")
    else:
        same(a["stage"] == b["stage"], "Different stage")
    for k in ("person", "sheet", "calibration", "span", "turnStepMm", "patchRadiusMm"):
        same(a[k] == b[k], f"Different {k}")
    same(set(a["views"]) == set(b["views"]), "Different cameras")
    for cam, before in a["views"].items():
        after = b["views"][cam]
        same(before["native"] == after["native"], "Different sensor")
        same(set(before["regions"]) == set(after["regions"]), "Different windows")
        same(before["spanPx"] == after["spanPx"], "Different projection")
        same(before["limits"] == after["limits"], "Different tolerances")
        for area, s in before["regions"].items():
            e = after["regions"][area]
            same(all(s[k] == e[k] for k in ("box", "domain")), "Different support")
            same(
                s["turns"]["reference"] == e["turns"]["reference"]
                and all(s[k]["valid"] == e[k]["valid"] for k in ("normal", "depth")),
                "Different valid pixels",
            )
            record = dict(
                person=a["person"],
                camera=cam,
                window=area,
                box=" ".join(map(str, s["box"])),
                before=a["export"],
                after=b["export"],
                domain=s["domain"],
                depth=s["depth"]["valid"],
                normal=s["normal"]["valid"],
                turns=s["turns"]["reference"],
            )
            old, new = [measures(r, before["spanPx"]) for r in (s, e)]
            for k, value in old.items():
                record[k + "Before"] = value
                record[k + "After"] = new[k]
            yield record


def write(names, baseline, candidate, dest):
    rows = []
    solvers = set()
    for person in names:
        filename = person + "-10-turns.json"
        a, b = [
            json.loads((root / filename).read_bytes()) for root in (baseline, candidate)
        ]
        same(a["person"] == person, "Person mismatch")
        solvers.add((a["solver"], b["solver"]))
        rows.extend(paired(a, b))
    same(len(solvers) == 1, "Multiple solvers per group")
    same(bool(rows), "No comparisons")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    print(
        f"{len(names)} subjects, {len(rows)} matched comparisons, {next(iter(solvers))}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    for key in ("before", "after", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    write(args.names, args.before, args.after, args.out)
