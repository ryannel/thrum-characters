"""Reopen the control and candidate with identical views and evaluation frames."""

from target import SUBJECT, HOME
from inspect_master import open_file, evaluated, render
from studio import save, board
import argparse


def row(folder):
    open_file(folder)
    frames = []
    for f, y, p, l in [(43, -28, 3, 44), (97, -71, 5, -36), (97, 145, -9, -41)]:
        v, t, r = evaluated(f)
        im = render(v, t, r, size=(695, 910), span=1880, yaw=y, pitch=p, light=l)
        frames.append(im)
    return frames


def compare(left, right):
    a, b = row(HOME / left), row(HOME / right)
    dest = HOME / right / "compare.jpg"
    save(
        board(
            [[a[1], b[1], a[2], b[2]]],
            [
                "Original bend",
                "Corrected bend",
                "Original reverse",
                "Corrected reverse",
            ],
            f"{SUBJECT.title}       ·       Pose-space corrections      /      same frame and lighting",
        ),
        dest,
        1500,
    )
    save(
        board([[a[0], b[0]]], ["Original reach", "Corrected reach"]),
        dest.with_name("reach.jpg"),
        1160,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("control")
    cli.add_argument("candidate")
    args = cli.parse_args()
    compare(args.control, args.candidate)
