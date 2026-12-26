"""Audit one-axis changes in the 3D guide without touching generated pixels."""

import numpy as np
from PIL import Image

from krea_fit import planned, ROOT
from krea_consistency import silhouette
from krea_fit_review import archive, record
from krea_fit_contours import matched, edges
from krea_fit_depth import WORDS
from krea_fit_shape_page import page
from krea_tint import read, encode, exact

ROWS = {
    "seat": (("trim", "a0", "round"), ("rightquarter", "right")),
    "bust": (("less", "a0", "more"), ("rightquarter", "right")),
    "waist": (("relax", "a0", "draw"), ("rightquarter", "front")),
}


def centre_span(mask, y):
    """Measure only the contiguous central subject, excluding separated arms."""
    if mask.shape != (1152, 768) or not mask[y, 384]:
        raise ValueError("Check central subject")
    left = np.flatnonzero(~mask[y, :384])
    right = np.flatnonzero(~mask[y, 384:])
    if not len(left) or not len(right):
        raise ValueError("Check edge")
    return int(384 + right[0] - left[-1] - 1)


def width(a):
    result = {}
    for value in (10, 14, 18):
        mask = silhouette(a, value)
        measure = {}
        for label, y in (("chest", 338), ("waist", 427), ("hips", 512)):
            span = [centre_span(mask, v) for v in range(y - 5, y + 6)]
            measure[label] = int(np.median(span))
        result[str(value)] = measure
    return result


def compare_words(part, view):
    phrase, views = WORDS[part]
    original = read(ROOT / ("dta0" + view + ".json"))
    n = "dtword" + part + view
    test = read(ROOT / (n + ".json"))
    if view not in views:
        raise ValueError("Check isolated text camera")
    for g in (original, test):
        g.pop("save")
    ph = test["positive"]["inputs"]
    if ph["text"].count(phrase) != 1:
        raise ValueError("Check phrase")
    ph["text"] = ph["text"].replace(phrase + " ", "")
    if test != original:
        raise ValueError("Unexpected second change")
    with Image.open(ROOT / (n + ".png")) as photo:
        a = np.asarray(photo.convert("RGB"))
    return n, edges(a)


def main():
    data = planned()
    rows = {}
    evidence = {}
    for part, (labels, views) in ROWS.items():
        evidence[part] = {}
        for view in views:
            names = ["dt" + key + view for key in labels]
            garment = matched(names)
            word_name, measures = compare_words(part, view)
            garment[word_name] = measures
            names.append(word_name)
            for n in names:
                if n not in rows:
                    rows[n] = record(n, data[n])
                stats = read(ROOT / (n + ".metrics"))
                if any(stats[k] != v for k, v in rows[n].items()):
                    raise ValueError("Check observation")
                if view != "right":
                    with Image.open(ROOT / (n + ".png")) as photo:
                        garment[n]["width"] = width(np.asarray(photo.convert("RGB")))
            evidence[part][view] = garment
            print(
                part,
                view,
                [
                    v["width"]["14"] if part == "waist" else v["12"]
                    for v in garment.values()
                ],
                flush=True,
            )
    if len(rows) != 21 or len({v["request"] for v in rows.values()}) != len(rows):
        raise ValueError("Check individual executions")
    raw = encode(evidence)
    exact(ROOT / "three-controls.json", raw, True)
    exact(ROOT / "shape-review.html", page(evidence, WORDS, packed=False), True)
    docs = {
        "index.html": page(evidence, WORDS, packed=True),
        "edges.json": raw,
        "Readme.txt": (
            "One change at a time • Orla fitting study\n\n"
            "Compare trim, a0, round for the seat, less, a0, more for the bust, and relax, a0, draw for the waist. "
            "Each trio differs only in the depth input and file prefix. The fourth sample (dtword) uses a0's guide "
            "and inserts just the short feature sentence after the first sentence. All are separate 768 × 1152 samples "
            "with identical stock Krea 2 Turbo and Patil depth adapter settings. The input folder contains 3D guides. "
            "Rightquarter is a 45 degree diagonal. Right is a profile. Front is straight on.\n\n"
            "The 9, 12, 16 records show teal edge coordinates. Smaller shortsRear gives more rear projection. "
            "Larger chestFront gives more forward projection in profile. Width uses the median over 11 horizontal lines "
            "centred on y=338,427,512 at three colour thresholds. Arms touching the torso can inflate these spans. "
            "Read waist width on the front and inspect the diagonal visually. Values are pixels, never measurements of "
            "the body under clothing. These are unsigned fitting proposals, unsuitable for texture baking.\n"
        ).encode(),
    }
    archive(ROOT.parent / "Orla-three-controls.zip", list(rows), rows, True, docs)


if __name__ == "__main__":
    main()
