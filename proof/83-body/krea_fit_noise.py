"""An independent seed perturbation, separate from the identical-recipe audit."""

from urllib.parse import urlencode

import numpy as np
from krea_fit import ROOT, planned
from krea_fit_ten import compare, observations, set_link, ORDER, LABELS, URL
from krea_fit_review import archive
from krea_review import distance
from krea_tint import read, exact, encode


def audit():
    data = planned()
    original = read(ROOT / "ten-result.json")
    rows, summary = {}, {}
    for who, name in (("a", "Orla"), ("b", "Transfer adult")):
        old, new = "dt" + who + "0", "dt" + who + "2"
        first = set_link(
            old, name + (" proposal" if who == "a" else "") + " • first pass"
        )
        second = set_link(new, name + " • seed 708")
        pairs = {}
        for view in ORDER:
            a, b = old + view, new + view
            rows[a], m0 = observations(a, data)
            rows[b], m1 = observations(b, data)
            if original["pairs"][who][view]["first"] != a or m0["angle"] != m1["angle"]:
                raise ValueError("Check seed pair")
            rec = compare(a, b, rows, seed_change=True)
            pair = (
                URL
                + first
                + "&"
                + urlencode(
                    dict(b=second, u=LABELS[view], v=LABELS[view], region="Fit")
                )
            )
            pairs[view] = dict(**rec, firstToGuide=m0, secondToGuide=m1, viewer=pair)

        def feature(prefix):
            return read(ROOT / (prefix + "front.metrics"))["face"]

        gap = distance(feature(old), feature(new))
        overlaps = np.asarray([r["repeatMaskIoU"] for r in pairs.values()])
        print(
            name,
            "median",
            np.round(np.median(overlaps, axis=0), 4),
            "min",
            np.round(overlaps.min(0), 4),
            "front gap",
            gap,
        )
        summary[who] = dict(pairs=pairs, frontLandmarkGap=gap)
    if len(rows) != 40 or len({r["request"] for r in rows.values()}) != 40:
        raise ValueError("Check 20 different seed pairs")
    exact(ROOT / "two-seeds.json", encode(summary), True)
    docs = {
        "paired-seeds.json": encode(summary),
        "Readme.txt": (
            "Orla · Seed test on the same A40\n\n"
            "Compare dta0 (seed 707) with dta2 (seed 708) at the same camera. Compare dtb0 with dtb2 for the second character. "
            "Other than the output filename, the only field that changes in a pair is the seed. Each received the same depth input. "
            "The original 707 frames also appear in the exact-repeat experiment. No image started a later image.\n\n"
            "The three repeatMaskIoU scores compare foreground masks at colour thresholds 9, 14 and 20. Both guides and clothing influence them. "
            "The front landmark gap averages 25 distances after levelling the pupils in pupil-spacing units. It is not a recognition score. "
            "Look at eyes, hands, elbows, clothing seams, floor contact and the lower cameras. Pixel equality is not expected between different seeds.\n"
        ).encode(),
    }
    archive(ROOT.parent / "Orla-two-seeds.zip", list(rows), rows, True, docs)


if __name__ == "__main__":
    audit()
