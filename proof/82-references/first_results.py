"""Reproduce the two pre-decision records from their pinned, offline evaluations."""

import argparse
import json

from bank import HERE, REVIEW, key, read
from contract import FROZEN, snapshot, verify
from recipe import DEVELOPMENT, TEST
from sets import inputs, load, reviewed

FIRST = HERE / "first.json"
COMMIT = "a42e04d48f4642e78a3707386ebeacbd4694bc37"
# The recorded plan IDs refer to empty slots, before the first submission.
PLANS = {
    "sanaa": "e27cb97ba2bde451b3036076e5dfd48456ae05a5e3a34562b4e22e0fead96d67",
    "lev": "4af26d272104a430c805d073d2933dbbdf78bb4860b069083e1bbd34b302501c",
}


def collect():
    frozen = read(FROZEN)
    verify(frozen, snapshot())
    catalog = read(REVIEW / "catalog.json")
    subjects = {}
    for name in TEST:
        cap, _ = inputs(name)
        active = load(catalog[name]["contour"]["review"])
        report = active["report"]
        record = dict(name=name, report=report, review=None)
        ptr = key(record)
        data = load(report)
        if (
            load(ptr) != record
            or data["name"] != name
            or data["evidence"] != key(cap)
            or data["version"] != frozen["version"]
            or data["evaluation"] != frozen["checks"]
        ):
            raise ValueError(f"{name}: mismatched first attempt")
        metrics = data["metrics"]
        subjects[name] = dict(
            originalPlan=PLANS[name],
            set=ptr,
            report=report,
            evidence=data["evidence"],
            reasons=data["reasons"],
            cost=data["cost"],
            bodyNormals=data["bodyNormal"],
            limitations=data["limitations"],
            maps={
                k: dict(axes=v["axes"], minIoU=v["minIoU"])
                for k, v in metrics["maps"].items()
            },
            body=metrics["body"],
            mouth=metrics["mouth"],
            face=metrics["faces"],
            parts=metrics["parts"],
            cheeks=metrics["cheeks"]["correlation"],
            rough=data["rough"]["models"],
        )
    return dict(frozenCommit=COMMIT, contract=key(frozen), subjects=subjects)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--record", action="store_true")
    args = cli.parse_args()
    result = collect()
    if args.record:
        if set(reviewed()) != set(DEVELOPMENT):
            raise ValueError("Record before either holdout decision")
        with FIRST.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    if result != read(FIRST):
        raise ValueError("First results changed")
    print("Both first results matched", key(result))
