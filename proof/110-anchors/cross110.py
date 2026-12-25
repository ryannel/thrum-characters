"""Cross the choice of frontal evidence and the presence of the same-view smile."""

import argparse
from acquire110 import Case, Trial
from cache100 import verify, read, pin
from edit import h3
from vowels102 import pair

CROSS = tuple(
    Case("nessa", a, k) for a in ("aa", "ee") for k in ("low", "right45")
) + tuple(Case(actor, "aa", "turn") for actor in ("fixturea", "fixtureb"))
ARMS = ("closed", "recast", "both")


def crossed(case, method):
    if case not in CROSS or method not in ARMS:
        raise ValueError("Check capture plan")
    original = case.name("prior")
    g = read(pin(original))
    p = g["condition"]["inputs"]["prompt"]
    seed = g["noise"]["inputs"]["noise_seed"]
    size = tuple(verify(original)["size"])
    anchor = case.name("anchor")
    front = Case(case.actor, case.action)
    first = (anchor, front.name("prior"))
    info = list(pair(case.actor, case.action, case.view))[-1]
    if (
        g != h3(p, first, size, seed)
        or info.sources != first + (case.name("smile"),)
        or read(pin(info.label)) != h3(info.text, info.sources, size, seed)
    ):
        raise ValueError("Check parent exposure")
    # Replace the third exposure with a real same-view frame with closed lips.
    # Maintain exactly three inputs and the same prompt, lens request and seed.
    covered = case.source("press" if case.actor == "nessa" else "brow")
    b = front.name("seen" if method in ("recast", "both") else "prior")
    sources = (anchor, b, case.name("smile") if method == "both" else covered)
    for name in sources:
        if tuple(verify(name)["size"]) != size:
            raise ValueError("Check source resolution")
    return Trial(case.name(method), sources, info.text, size, seed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--stage", action="store_true", help="Pin plans on this computer only"
    )
    cli.add_argument("--methods", nargs="+", choices=ARMS, default=ARMS)
    args = cli.parse_args()
    for arm in args.methods:
        for c in CROSS:
            q = crossed(c, arm)
            if args.stage:
                q.stage()
            print(q.label, q.size, q.seed, q.sources)
