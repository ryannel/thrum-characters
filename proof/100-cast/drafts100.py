"""Reproduce the exact requests, never submit. Re-running checks existing recipes."""

import argparse
from original import krea, plan
from closeup import frame as close, text
from edit import headshot
from casting import frame
from anchor100 import frame as angle

from volume100 import test as curve


def portrait():
    size = (2048, 2560)
    return [
        close("hero"),
        plan("hero8", "krea", krea(text("front"), size, 707, 8), text("front"), size),
        close("heroturn", "turn"),
        close("heroside", "side"),
    ]


def figures():
    shapes = [curve("curve" + str(i), i, "turn") for i in range(3)]
    return (
        shapes
        + [angle("chosen" + v, 1328, v) for v in ("front", "side", "backturn", "back")]
        + [frame("catalog" + v, v) for v in ("side", "front", "back", "backturn")]
        + [frame("sport" + v, v, 2) for v in ("front", "side", "back")]
        + [frame("fitness" + v, v, 1) for v in ("side", "back", "front")]
    )


def hairless():
    return [
        headshot("clear", "hero"),
        headshot("flat", "hero", True),
        headshot("clearturn", "heroturn"),
        headshot("clearside", "heroside"),
    ]


if __name__ == "__main__":
    groups = dict(portrait=portrait, figures=figures, hairless=hairless)
    cli = argparse.ArgumentParser()
    cli.add_argument("group", choices=list(groups))
    args = cli.parse_args()
    print(" ".join(groups[args.group]()))
