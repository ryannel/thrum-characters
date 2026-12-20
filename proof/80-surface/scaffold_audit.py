"""Replay the two possible crops against the original camera receipt.

Read the registration files only. This check never refits a camera or changes
a cast member. A different vertex numbering can describe identical triangles.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import numpy as np

from assessment import read, require, sha
from make_heads import CACHE_ROOT, ROOT, name, signature

sys.path.insert(0, str(ROOT / "pipeline"))
from clay import registration
from depth.rays import digest


def cut(initial, fitted, span):
    surface = registration.Surface(initial)
    v = surface.smooth(fitted)
    t = registration.head_triangles(v, surface.tri, span)
    stats = dict(vertices=len(surface.ids), triangles=len(t), indices=digest(t), xyz=digest(v[t]))
    return stats, v[t]


def inspect(root, *, check_load=True):
    packed, registered = root / "input", root / "registered"
    record = read(registered / "cameras.json")
    source = packed / "source.json"
    scaffold = registered / "scaffold.npz"
    require(sha(source) == record["pack"], "Changed source")
    require(sha(scaffold) == record["reference"], "Changed scaffold")
    require(record["neckCut"] == registration.NECK_CUT, "Changed cut plane")
    recipe = read(source)["recipe"]
    with np.load(scaffold, allow_pickle=False) as data:
        body = data["body"]
    a, prior = cut(registration.template(recipe), body, record["span"])
    b, recut = cut(body, body, record["span"])
    for row in (a, b):
        row["matches"] = row["indices"] == record["comparisonTriangles"]
    require(a["matches"], "The original template does not reproduce the saved cut")
    if check_load:
        reload, *_, same = registration.load(packed, registered)
        require(np.array_equal(body, reload) and same == record, "Reload changed observations")
    return dict(
        calibration=sha(registered / "cameras.json"),
        scaffold=sha(scaffold),
        expected=record["comparisonTriangles"],
        template=a,
        fitted=b,
        maxDisplacementMm=(
            float(np.abs(prior - recut).max()) if prior.shape == recut.shape else None
        ),
        checkedLoad=check_load,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("people", type=name, nargs="+")
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cuts-only", action="store_true")
    args = cli.parse_args()
    result = {}
    for subject in args.people:
        root = CACHE_ROOT / "sheets" / subject / f"{args.seed}-clean"
        row = inspect(root, check_load=not args.cuts_only)
        print(subject, row["template"]["matches"], row["fitted"]["matches"],
              row["maxDisplacementMm"], flush=True)
        result[subject] = row
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = dict(source=signature(), loader=sha(Path(registration.__file__)), inputs=result)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
