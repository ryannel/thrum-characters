"""Reproduce the supplemental measurements on the later men's captures."""

import argparse
from contextlib import redirect_stdout
import json
import sys
from swimmer_review import HERE, MEN, REVIEW, configure, publish
from bank import read, key


def surface(name, stamp):
    """Use exactly the evaluated meshes, even when waiting for a visual decision."""
    import footprint
    from reference_views import load

    report = load(stamp)
    data = footprint.evaluate(name, report["roles"][2], approved=stamp)
    publish([name])
    return data


def measure(name):
    import suite
    import angle_cost
    import body_samples
    import openings
    import seam_review
    import tolerance

    names = (name,)
    suite.refresh(names, name, False)
    cast = suite.collect(names, name, False)
    coverage = cast["subjects"][name]["coverage"]
    return dict(
        cast=cast,
        skin_overlaps={name: body_samples.study(name)},
        edges={name: seam_review.study(name)},
        subsets=dict(keys={name: angle_cost.study(name)[0]}),
        openings={name: openings.study(coverage["key"])},
        tolerance={name: tolerance.study(name)},
    )


def main(name, record=False, refresh=False, preview=False):
    sets = configure()
    from review_pack import match, stages, present
    import openings

    source = HERE / f"swimmer-{name}.json"
    if preview:
        index = read(REVIEW / "catalog.json")[name]["contour"]
        stamp = sets.load(index["review"])["report"]
        return surface(name, stamp)
    if record or refresh:
        observed = measure(name)
        if record:
            with source.open("x") as handle:
                json.dump(observed, handle, indent=2, allow_nan=False)
                handle.write("\n")
        match(name, observed, read(source))
    result = sets.run(name)
    if result["issues"] or result.get("flags"):
        raise ValueError(result)
    expected = read(source)
    entry = expected["cast"]["subjects"][name]
    if entry["set"] != result["review"] or entry["report"] != result["report"]:
        raise ValueError("Selected revision differs")
    checked = set()
    rebuilt = []
    index = read(REVIEW / "catalog.json")
    for wanted, rebuild in stages(name, expected):
        if not present(index, name, wanted, checked):
            rebuild()
            index = read(REVIEW / "catalog.json")
            if not present(index, name, wanted, checked):
                raise ValueError(f"{name} cannot reproduce {wanted}")
            rebuilt.extend(wanted)
    match(
        "openings", openings.study(entry["coverage"]["key"]), expected["openings"][name]
    )
    publish([name])
    return dict(
        name=name,
        set=entry["set"],
        report=entry["report"],
        checks=key(expected),
        diagnosticImages=len(checked),
        rebuilt=rebuilt,
        providerRequests=0,
        reviewCalls=0,
        retries=0,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=MEN)
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--preview", action="store_true", help="Project a candidate onto its own fit"
    )
    group.add_argument(
        "--record", action="store_true", help="Record a signed-off revision once"
    )
    group.add_argument(
        "--refresh",
        action="store_true",
        help="Check all exports and measurements again",
    )
    args = cli.parse_args()
    with redirect_stdout(sys.stderr):
        result = main(**vars(args))
    print(json.dumps(result, indent=2, allow_nan=False))
