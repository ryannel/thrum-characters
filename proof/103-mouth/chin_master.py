"""Relate the existing expression targets to the jaw, independently of the images."""

from time import monotonic
import argparse
import numpy as np
from perform_views import Face
from lip_rings import BOOTH
from perform import change
from conform import islands
from installed import install
from inspection.chin_motion import Mandible
from harness.jaw_coupling import correction
from interior import components


def rig(master):
    f = Face(master, "angles")
    p = change(f.keys, {}) + f.origin
    n = len(f.rest)
    ids = np.unique(f.t[f.r == 4])
    movement = np.linalg.norm(
        p[ids] - f.origin - change(f.keys, {"jawOpen": 1.0})[ids], axis=1
    )
    upper, lower = ids[movement < 0.01], ids[movement > 0.05]
    if len(upper) + len(lower) != len(ids):
        raise ValueError("Ambiguous arch")
    pupil = p[np.unique(f.t[f.r == 3])]
    pos = pupil[:, 0] > f.seam[0]
    span = float(np.linalg.norm(pupil[pos].mean(0) - pupil[~pos].mean(0)))
    q, _, isl = islands()
    skin = f.t[f.r == 0]
    mask = np.zeros(n, bool)
    mask[np.unique(q[isl == 1])] = True
    mask[np.unique(BOOTH)] = True
    return f, p, upper, lower, span, mask, skin


def run(label, master="slip3", actions=None, mix=0.72):
    tick = monotonic()
    f, p, upper, lower, span, mask, skin = rig(master)
    n = len(f.rest)
    rows = {}
    for k, item in f.rec["actions"].items():
        if actions and k not in actions:
            continue
        if not item["controls"].get("Detail " + k.title()):
            print("No exclusive channel. Retain the protected pose", k)
            continue
        pos = change(f.keys, item["controls"])
        q = pos + f.origin
        jaw = Mandible.from_rows(p, q, upper, lower)
        delta, status = correction(p[:n], q[:n], jaw, span, f.seam, mask, skin, mix=mix)
        target = pos.copy()
        target[:n] += delta
        contacts = components(target, f.t, f.r)[0]
        if contacts:
            raise ValueError((k, contacts))
        if not np.array_equal(target[:n][mask], pos[:n][mask]):
            raise ValueError("Changed protected surfaces")
        rows[k] = (
            delta,
            target,
            dict(mix=mix, span=span, rigid=jaw.residual, solver=status),
        )
        print(k, status, flush=True)
    if not rows or (actions and set(actions) != set(rows)):
        raise ValueError("Unknown actions")
    install(master, label, "chin", tick, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--master", default="slip3")
    cli.add_argument("--actions", nargs="+")
    cli.add_argument("--mix", type=float, default=0.72)
    run(**vars(cli.parse_args()))
