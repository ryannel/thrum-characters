"""Same-pose hand detail on loaded masters. Illuminate from both sides."""

from target import SUBJECT, HOME
from inspect_master import open_file, evaluated, render
from studio import save, board
from master import AXES
import numpy as np
import argparse


def row(folder, level=None):
    body, rig = open_file(folder)
    if level:
        mod = body.modifiers["Sculpt detail"]
        mod.levels = min(mod.total_levels, level)
    frames = []
    for f, views in [
        (1, [(-8, 3, -61), (174, -4, 69)]),
        (43, [(16, 3, 11), (-65, -25, -72)]),
    ]:
        v, t, r = evaluated(f)
        centre = (
            np.array(rig.matrix_world @ rig.pose.bones["LeftHandMiddle1"].head)
            @ AXES
            * 1000
        )
        centre[1] += 9
        ids = np.linalg.norm(v - centre, axis=1) < 242
        keep = ids[t].all(1)
        ix = np.flatnonzero(ids)
        inv = np.empty(len(v), int)
        inv[ix] = np.arange(len(ix))
        for y, p, light in views:
            im = render(
                v[ix],
                inv[t[keep]],
                r[keep],
                focus=centre,
                span=238,
                size=(618, 694),
                yaw=y,
                pitch=p,
                light=light,
                up=20,
            )
            frames.append(im)
    return frames


def compare(left, right, level=None):
    a, b = row(HOME / left, level), row(HOME / right, level)
    for i, name in [(0, "palm"), (2, "gesture")]:
        save(
            board(
                [[a[i], b[i], a[i + 1], b[i + 1]]],
                ["First body", "Articulated fit", "First body", "Articulated fit"],
                f"{SUBJECT.title}          ·          "
                + ("Open hand" if not i else "Reach and curl")
                + "     /     Blender readback",
            ),
            HOME / right / (name + ".jpg"),
            2000,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("left")
    cli.add_argument("right")
    cli.add_argument("--level", type=int)
    args = cli.parse_args()
    compare(args.left, args.right, args.level)
