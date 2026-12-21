"""Record the development contract once. Check sources and decisions without opening a test subject."""

import argparse
import json
from pathlib import Path
from bank import ROOT, HERE, read, filehash, key
from sets import inputs, reviewed, VERSION_CHECK, RULES, VERSION, DEVELOPMENT, TEST
from recipe import SLOTS, BUDGET, OPTIONAL

FROZEN = HERE / "freeze.json"


def dependencies():
    local = """contract.py freeze.md capture.py generate.py recipe.py intake.py layouts.py
    bank.py fields.py sets.py slopes.py reference_views.py measure.py rough.py refits.py
    likeness.py parts.py texture.py ledger.py validate_views.py patches.py offline_proof.py suite.py sampling.py framing.py footprint.py challenge.py"""
    pipeline = """banana.py capture_light.py landmarks.py raster.cpp raster.py depth/camera.py
    depth/fusion.py depth/palette.py depth/rays.py"""
    return [
        *(HERE / name for name in local.split()),
        *(ROOT / "pipeline" / name for name in pipeline.split()),
        *sorted((ROOT / "pipeline/sculpt").glob("*.py")),
    ]


def snapshot():
    approvals = reviewed()
    decisions = {}
    for name in DEVELOPMENT:
        cap, _ = inputs(name)
        entry = approvals[name]
        if entry["sources"] != key(cap) or not entry["decision"].strip():
            raise ValueError(f"{name}: unverified development assessment")
        decisions[name] = dict(
            evidence=entry["sources"],
            report=entry["report"],
            set=key(dict(name=name, report=entry["report"], review=entry)),
        )
    return dict(
        version=VERSION,
        checks=VERSION_CHECK,
        thresholds=RULES,
        development=decisions,
        tests=list(TEST),
        budget=dict(
            requests=len(SLOTS),
            retries=0,
            forecastUSD=sum(BUDGET.values()),
            slotsUSD=BUDGET,
            optional=OPTIONAL,
        ),
        parents=SLOTS,
        sha256={str(p.relative_to(ROOT)): filehash(p) for p in dependencies()},
    )


def verify(frozen, observed):
    if frozen == observed:
        return
    changed = [
        k
        for k in set(frozen["sha256"]) | set(observed["sha256"])
        if frozen["sha256"].get(k) != observed["sha256"].get(k)
    ]
    changed.extend(
        k
        for k in set(frozen) | set(observed)
        if k != "sha256" and frozen.get(k) != observed.get(k)
    )
    raise ValueError("Frozen contract differs in " + ", ".join(sorted(changed)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--record",
        action="store_true",
        help="Create the initial snapshot before either test",
    )
    args = cli.parse_args()
    state = snapshot()
    if args.record:
        if set(reviewed()) != set(DEVELOPMENT) or any(
            (ROOT / ".cache/references82/inputs" / n).exists() for n in TEST
        ):
            raise ValueError(
                "Freeze needs the five development sets and no holdout trials"
            )
        with Path(FROZEN).open("x") as f:
            json.dump(state, f, indent=2, sort_keys=True)
            f.write("\n")
    verify(read(FROZEN), state)
    print(VERSION, VERSION_CHECK, key(state), "matched")
