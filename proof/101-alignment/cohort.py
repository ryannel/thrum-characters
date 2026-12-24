"""Publish a cast comparison to the inspection desk. No mutable aliases."""

from collections import Counter
import argparse
from history import register, open_run, INDEX, CACHE
from inspection.records import Record, token, stream, signature, compare
from inspection.cohort import assessment
from cache100 import read


def resolve(study):
    entry = read(INDEX / (token(study) + ".json"))
    if entry["key"] != study or not entry["before"]:
        raise ValueError("A published pair is required")
    inputs = []
    for k in ("before", "after"):
        meta = entry[k]
        data, info = open_run(meta["label"])
        if info != meta:
            raise ValueError("Changed evidence")
        inputs.append(data)
    if entry["changes"] != compare(*inputs):
        raise ValueError("Changed comparison")
    return (study, *inputs)


def publish(label, studies, gate=False):
    key = token(label)
    grid = assessment([resolve(s) for s in studies])
    root = CACHE / key
    root.mkdir(exist_ok=False)
    cols = grid["actors"]
    book = Record("cast", key, signature(grid), "panel", "cohort", grid["rules"])
    for k, row in grid["rows"].items():
        a, b, zone, metric = k.split("/")
        if a + "/" + b not in book.cases:
            book.case(a, b, studies)
        cells = row["cells"].values()
        state = (
            "failed"
            if any(v["change"] in ("lost", "regressed") for v in cells)
            else "review"
        )
        book.add(
            a + "/" + b,
            zone,
            metric,
            state,
            "regressions",
            error=sum(v["change"] in ("lost", "regressed") for v in cells),
            coverage=sum(v["new"] is not None for v in cells) / len(cells),
            measured_unit=row["unit"],
            budget=row["budget"],
            cells=row["cells"],
        )
    book.save(
        root,
        columns=cols,
        groups=grid["groups"],
        repeated=grid["repeated"],
        regression=grid["regression"],
    )
    with (root / "ledger.json").open("xb") as h:
        h.write(stream(grid))
    for actor, info in cols.items():
        statuses = Counter(r["cells"][actor]["change"] for r in grid["rows"].values())
        print(
            actor,
            info["split"],
            dict(statuses),
            "rejected",
            list(info["rejected"]),
            flush=True,
        )
    register(key, key)
    print("Repeated flags", len(grid["repeated"]), "across", len(cols), "actors")
    if gate and grid["regression"]:
        raise SystemExit(2)
    return grid


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("studies", nargs="+")
    cli.add_argument("--gate", action="store_true")
    publish(**vars(cli.parse_args()))
