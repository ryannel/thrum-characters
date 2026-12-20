"""Measure every step, including regressions in all previously observed views."""

import argparse
import csv
import json
from pathlib import Path
from turn_compare import same, paired


def compare(person, exports, root):
    order = list(exports["views"])
    states = exports["surfaces"]
    same(len(states) == len(order) > 1, "Missing steps")
    previous = None
    before = None
    for stage, state in enumerate(states, 1):
        audit = json.loads((root / f"{person}-{stage:02d}-turns.json").read_bytes())
        same(
            audit["person"] == person and audit["sheet"] == exports["sheet"],
            "Wrong input",
        )
        same(stage == state["stage"] and len(state["used"]) == stage, "Unexpected step")
        same(
            (previous is None or state["used"][:-1] == previous)
            and len(set(state["used"])) == stage
            and set(state["used"]) <= set(order),
            "Different sequence",
        )
        previous = state["used"]
        same(state["glb"]["sha256"] == audit["glb"], "Geometry changed")
        same(set(audit["views"]) == set(order), "Missing views")
        for key in ("export", "solver", "calibration", "stage"):
            same(state[key] == audit[key], f"Different {key}")
        if before is not None:
            for row in paired(before, audit, consecutive=True):
                camera = row["camera"]
                status = (
                    "entering"
                    if camera == previous[-1]
                    else ("earlier" if camera in previous else "later")
                )
                yield dict(stage=stage, added=previous[-1], status=status, **row)
        before = audit


def write(people, manifest, reviews, dest):
    exports = json.loads(manifest.read_bytes())
    same(len(set(people)) == len(people) > 0, "Choose distinct people")
    signatures = {
        (x["solver"], tuple(x["used"]))
        for p in people
        for x in exports[p]["surfaces"][-1:]
    }
    same(len(signatures) == 1, "Multiple solvers or merge sequences")
    rows = [
        row for person in people for row in compare(person, exports[person], reviews)
    ]
    same(bool(rows), "Missing camera comparisons")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
    print(
        f"{len(people)} subjects, {len(rows)} matched comparisons across consecutive steps"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    for key in ("manifest", "reviews", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    write(args.names, args.manifest, args.reviews, args.out)
