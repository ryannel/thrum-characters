"""Measure changes to a reference after a redraw, with no shape or colour alignment."""

import json
import numpy as np
from measure import iou, skin
from texture import sheet, compare, sample, rgb


def paired(a, b, x, y):
    if a.shape != b.shape or x.shape != y.shape or x.shape != a.shape[:2]:
        raise ValueError("Compare identical grids only")
    sa, sb = skin(a, x), skin(b, y)
    common = x & y
    shared = sa & sb
    if not common.any() or not shared.any():
        raise ValueError("No matching skin")
    delta = np.abs(a[shared].astype("i2") - b[shared])
    return dict(
        outline=round(iou(x, y), 5),
        before=round(float(sa[common].mean()), 5),
        after=round(float(sb[common].mean()), 5),
        added=round(float((sb & ~sa)[common].mean()), 5),
        lost=round(float((sa & ~sb)[common].mean()), 5),
        combined=round(float((sa | sb)[common].mean()), 5),
        sharedError=round(float(delta.mean()), 3),
        sharedUnchanged=round(float((delta.max(axis=1) == 0).mean()), 5),
    )


def compare_roles(name, ref, role):
    a, left = sheet(name, ref)
    b, right = sheet(name, role)
    result = {}
    for angle in a["views"]:
        fr = [row["frames"][angle] for row in [a, b]]
        result[angle] = paired(
            *[rgb(f) for f in fr], *[rgb(f, "mask")[:, :, 0] > 128 for f in fr]
        )
    summary = {
        k: round(float(np.mean([v[k] for v in result.values()])), 5)
        for k in result["Front"]
    }
    return dict(
        source=left,
        revision=right,
        cheeks=compare(sample(a), sample(b)),
        mean=summary,
        views=result,
    )


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            {s: compare_roles("orla", "zones", s) for s in sys.argv[1:]}, indent=2
        )
    )
