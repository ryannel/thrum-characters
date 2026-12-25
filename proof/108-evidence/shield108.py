"""Preserve material exposure while fitting lip and cheek silhouettes."""

import argparse
import numpy as np
from step108 import run, collect, STEP
from harness.visible_mouth import Border
from mouth import GROUPS


class Exposure:
    def __init__(self, pull, hold, step_limit):
        self.settings = dict(pull=pull, preserve=hold, limit=step_limit)
        self.refs = {}
        self.anchor = {}

    def __call__(self, m, v, s, lab, p, d, step, metrics):
        cache = self.refs.setdefault(id(v), {})
        anchors = self.anchor.setdefault(id(v), [])
        if "enamel" in v.exclude:
            return []
        save = not cache
        out = []
        for kind in ("lower_teeth", "upper_teeth", "tongue"):
            if v.z[kind + "_core"].sum() * STEP**2 < 4.0:
                continue
            if kind not in cache:
                cache[kind] = Border.sample(v.z[kind + "_likely"], STEP)
            ref = cache[kind]
            edge = Border.sample(np.isin(lab, GROUPS[kind]), STEP)
            i = edge.inside
            j = edge.outside
            con = (
                (s.hit.ravel()[j] >= 0)
                & (s.part.ravel()[j] == 1)
                & (s.depth.ravel()[j] >= s.depth.ravel()[i] - 0.7)
            )
            if not con.any():
                continue
            src = edge.at(con)
            if save:
                # The prior was actually visible at these boundary rays.
                # Penalise displacement along the normal, permit sliding along the edge.
                weight = np.full(len(src.xy), self.settings["preserve"])
                item = collect(
                    m,
                    v,
                    s,
                    p,
                    src.outside,
                    src.axis,
                    np.zeros(len(weight)),
                    weight,
                    d,
                    step,
                )
                if item is not None:
                    anchors.append(item)
            # Direction is positive when the occluding skin should reveal more.
            if self.settings["pull"]:
                for use, n, res, w in src.pairs(ref, max_distance=5.0):
                    cap = self.settings["limit"]
                    item = collect(
                        m,
                        v,
                        s,
                        p,
                        src.outside[use],
                        n,
                        np.clip(res, -cap, cap),
                        w * self.settings["pull"] * np.sqrt(0.5),
                        d,
                        step,
                    )
                    if item is not None:
                        out.append(item)
        return out + anchors


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument(
        "--actions", nargs="+", default=["smile", "aa", "ee", "labial", "bite"]
    )
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--pull", type=float, default=2.0)
    cli.add_argument("--preserve", type=float, default=2.0)
    cli.add_argument("--limit", type=float, default=1.0)
    cli.add_argument("--rounds", type=int, default=5)
    opts = vars(cli.parse_args())
    force = Exposure(opts.pop("pull"), opts.pop("preserve"), opts.pop("limit"))
    run(**opts, exposure=force)
