"""One-factor geometry control on two frozen cameras. Never publishes a mesh.

Replay from the exact same pre-refinement arrays and skip only the new tangent
fit and grazing continuation. All visibility, export and scoring checks run.
"""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from atlas import location, ROOT
from study import key


def run(name, base, tag):
    from run_pair import Pair, CACHE, check, core, frame, merge, normals, read, save
    from third import checked_pair
    from record_pair import digest
    from method import fingerprint

    if base == tag or (CACHE / f"{tag}-verified.json").exists():
        raise ValueError("Choose a fresh control tag")
    p = Pair(name)
    _, original, _, _ = checked_pair(p.s, base)
    camera, seed, depth = [
        CACHE / (base + suffix) for suffix in ("-paired.json", "-paired-seedA.npy", "-paired-z.npy")
    ]
    frame(p, base + "-paired")
    p.q[:, 2] = np.load(seed, allow_pickle=False)
    normals(p)
    before = np.load(depth, allow_pickle=False)
    save(CACHE / (tag + "-paired.json"), read(camera))
    info = dict(
        export=original["key"],
        source=p.s.raw["inputs"]["sheet"],
        frozen={path.name: digest(path) for path in (camera, seed, depth)},
        script=digest(Path(__file__)),
        method=fingerprint(base),
        disabled=["fit_tangents", "continue_slope", "agree"],
    )

    def keep_range(_, z, *args, **kwargs):
        return z

    with (
        patch.object(core, "fit_tangents", keep_range),
        patch.object(core, "continue_slope", keep_range),
        patch.object(core, "agree", keep_range),
    ):
        q, z = core.reciprocal(p, before)
        q = core.edge(p, q, z)
    mesh = merge(p, q, z, tag)
    card = check(p.s, p.f, p.c, mesh, tag)
    checked_pair(p.s, tag)
    info["control"] = card["key"]
    save(CACHE / f"{tag}-control.json", info)
    print("Verified control", name, card["key"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", type=key)
    parser.add_argument("base", type=key)
    parser.add_argument("tag", type=key)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", type=key, default="clean")
    args = parser.parse_args()
    cache = location(args.name, args.seed, args.variant)
    os.environ.update(
        THRUM_OFFLINE="1", THRUM_MERGE_CACHE=str(cache), THRUM_MERGE_REPORT=str(cache / "verified")
    )
    sys.path.append(str(ROOT / ".cache/surface80/deps"))
    run(args.name, args.base, args.tag)


if __name__ == "__main__":
    main()
