"""Pin the later, shared swimwear change before a transfer replay on Lev."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PATH = HERE / "swimmer-freeze.json"


def verify_transfer():
    # Keep every verification import (which forces offline mode) out of
    # the submission process. A failure prevents a new request.
    subprocess.run([sys.executable, __file__], check=True, stdout=sys.stderr)


def snapshot():
    from swimmer_review import STORE, VERSION, MEN, configure
    from bank import key, read, filehash

    subprocess.run([sys.executable, str(HERE / "first_results.py")], check=True)
    sets = configure()
    original = read(HERE / "freeze.json")
    if original["thresholds"] != sets.RULES or original["checks"] != sets.VERSION_CHECK:
        raise ValueError("The original intake gates must be unchanged")
    decisions = dict(original["development"])
    for name in MEN[:2]:
        inputs, _ = sets.inputs(name)
        entry = sets.reviewed()[name]
        report = sets.load(entry["report"])
        if (
            entry["sources"] != key(inputs)
            or report["evidence"] != key(inputs)
            or report["reasons"]
            or not entry["decision"].strip()
            or report["cost"]["requests"] != original["budget"]["requests"]
            or report["cost"]["retries"]
        ):
            raise ValueError(f"{name}: revised trial lacks a passing review")
        decisions[name] = dict(
            evidence=entry["sources"],
            report=entry["report"],
            set=key(dict(name=name, report=entry["report"], review=entry)),
        )
    paths = [
        "swimmer.py",
        "swimmer_review.py",
        "swimmer_freeze.py",
        "swimmer-freeze.md",
        "first.json",
        "freeze.json",
    ]
    state = dict(
        version=VERSION,
        tests={
            "sanaa": "original approval, unchanged request",
            "lev": "one later transfer, already seen",
        },
        criteria=original["thresholds"],
        evaluation=original["checks"],
        parents=original["parents"],
        budget=original["budget"],
        development=decisions,
        sha256={k: filehash(HERE / k) for k in paths},
    )
    return state, STORE / "inputs" / MEN[-1]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--record", action="store_true")
    args = cli.parse_args()
    state, trial = snapshot()
    if args.record:
        if trial.exists():
            raise ValueError("Too late to freeze a transfer")
        with PATH.open("x") as handle:
            json.dump(state, handle, sort_keys=True, indent=2)
            handle.write("\n")
    if json.loads(PATH.read_bytes()) != state:
        raise ValueError("Swimwear contract changed")
    print(state["version"], "matched")
