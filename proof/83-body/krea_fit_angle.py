"""Audit only like-for-like clothed, right-facing photos in the chosen diagonal pose."""

import argparse
import json
import numpy as np
from PIL import Image
from krea_fit import ROOT, read, encode, digest, exact


def offsets(pose, sign):
    """Signed across-image distance from visible heel to toe on both feet."""
    p = np.asarray(pose)
    if p.shape != (33, 3) or sign not in (-1, 1):
        raise ValueError("Check body observation")
    return [
        round(float(sign * (p[i + 2, 0] - p[i, 0])), 1)
        if min(p[i, 2], p[i + 2, 2]) >= 0.5
        else None
        for i in (29, 30)
    ]


def span(a, threshold=9):
    """Median-filter the teal edges. Measurements are pixels in the projected image."""
    if a.shape != (1248, 832, 3):
        raise ValueError("Only 832 by 1248 matching diagonals")
    s = a.astype(np.int16)
    mask = np.minimum(s[:, :, 1], s[:, :, 2]) - s[:, :, 0] >= threshold
    left = []
    right = []
    for row in mask[310:680]:
        runs = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        hit = [(i, j) for i, j in runs if i <= 408 < j and j - i >= 72]
        if len(hit) != 1:
            left.append(np.nan)
            right.append(np.nan)
        else:
            i, j = hit[0]
            left.append(i)
            right.append(j)

    def clean(x):
        return np.nanmedian(
            np.lib.stride_tricks.sliding_window_view(np.array(x), 11), axis=1
        )

    lo, hi = clean(left), clean(right)
    # Row 315 in the image is entry zero after centring the 11-row median.
    gap = (hi - lo)[105:175]
    if (
        not np.all(np.isfinite(gap))
        or not np.isfinite(hi[10:94]).any()
        or not np.isfinite(lo[246:348]).any()
    ):
        raise ValueError("Cannot locate the one-piece")
    wi = int(np.argmin(gap)) + 105
    return dict(
        waistRow=wi + 315,
        waistSpan=int(hi[wi] - lo[wi]),
        bustReach=int(np.nanmax(hi[10:94]) - hi[wi]),
        seatReach=int(lo[wi] - np.nanmin(lo[246:348])),
    )


def audit(name):
    p = ROOT / (name + ".png")
    row = read(p.with_suffix(".metrics"))
    if digest(p) != row["photo"] or row["view"] not in ("quarter", "rightquarter"):
        raise ValueError("Check matched angle")
    v = np.asarray(row["pose"])
    if v.shape != (33, 3):
        raise ValueError("Need a visible subject")
    sign = 1 if row["view"] == "rightquarter" else -1
    result = dict(sha256=row["photo"], feet=offsets(v, sign), joints=row["error"])
    if any(n.endswith("closerightquarter832.png") for n in row["inputs"]):
        with Image.open(p) as photo:
            a = np.asarray(photo.convert("RGB"))
        result["teal"] = {str(t): span(a, t) for t in (6, 9, 12)}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="+")
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    rows = {n: audit(n) for n in args.names}
    if args.save:
        exact(ROOT / "diagonal.json", encode(rows), True)
    for k, v in rows.items():
        print(k, v["feet"], v["joints"]["mean"], json.dumps(v.get("teal", {}).get("9")))
