"""Additional live probes for closed expressions absent from the performance stack."""

from itertools import combinations
from articulation100 import arrangements, blend
from oral_stack import run
import argparse


def missing(controls, recipes, steps=4, extra=True):
    targets = {k: x["controls"] for k, x in recipes["actions"].items()}
    test = {"blink", "seal"}
    if not test.issubset(targets) or not all(
        recipes["actions"][k]["sealed"] for k in test
    ):
        raise ValueError("Check pose set")
    for k in sorted(test):
        for j in range(1, steps + 1):
            t = j / steps
            yield f"pose/{k}/{t:g}", blend({}, targets[k], t)
    if extra:
        for a, b in combinations(sorted(targets), 2):
            if a in test or b in test:
                for j in range(1, steps):
                    t = j / steps
                    yield f"between/{a}-{b}/{t:g}", blend(targets[a], targets[b], t)


def departures(controls, recipes, steps=4, extra=True):
    """Sample the first third of each oral action where contact must release."""
    for k, item in arrangements(controls, recipes, steps, False):
        if not (
            k.startswith(("control/mouth", "control/jaw"))
            or (k.startswith("pose/") and k.endswith("/1"))
        ):
            continue
        for t in (0.05, 0.10, 0.17, 0.23, 0.30):
            label = k.removesuffix("/1")
            yield f"release/{label}/{t:g}", blend({}, item, t)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="teeth2")
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2])
    cli.add_argument("--departures", action="store_true")
    opts = vars(cli.parse_args())
    src = departures if opts.pop("departures") else missing
    run(**opts, pose_source=src)
