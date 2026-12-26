"""Audit one requested feature under matched text and depth controls, completely offline."""

import cv2
import numpy as np
from PIL import Image
from krea_fit import ROOT, planned
from krea_fit_review import archive, record
from krea_fit_sheet import check
from krea_tint import read, encode, exact

NAMES = {
    v: ["dt" + prefix + v for prefix in ("trim", "a0", "round")]
    for v in ("rightquarter", "right")
}


def edges(a):
    if a.shape != (1152, 768, 3):
        raise ValueError("Check body framing")
    c = a.astype(np.int16)
    d = np.minimum(c[:, :, 1], c[:, :, 2]) - c[:, :, 0]
    answer = {}
    for value in (9, 12, 16):
        # Ignore isolated background pixels. Retain the endpoints of teal
        # garment runs at least nine pixels wide, even when an arm splits one.
        mask = cv2.morphologyEx(
            np.uint8(d >= value), cv2.MORPH_OPEN, np.ones((1, 9), np.uint8)
        )
        valid = mask.sum(1) >= 36
        left = np.argmax(mask, axis=1)
        right = 767 - np.argmax(mask[:, ::-1], axis=1)

        def sample(x, lo, hi, pct):
            good = x[lo:hi][valid[lo:hi]]
            if good.size < (hi - lo) * 0.9:
                raise ValueError("Check teal rim")
            return round(float(np.percentile(good, pct)), 2)

        answer[str(value)] = dict(
            chestFront=sample(right, 300, 385, 95),
            shortsRear=sample(left, 510, 610, 5),
            shortsFront=sample(right, 480, 530, 80),
        )
    return answer


def matched(names):
    graphs = []
    data = {}
    for n in names:
        g = read(ROOT / (n + ".json"))
        g.pop("guide")
        g.pop("save")
        graphs.append(g)
        with Image.open(ROOT / (n + ".png")) as photo:
            data[n] = edges(np.asarray(photo.convert("RGB")))
    if any(item != graphs[0] for item in graphs[1:]):
        raise ValueError("Changed graph outside guide")
    return data


def main():
    data = planned()
    sets = ("u0", "u5", "u3", "u8", *NAMES["rightquarter"], *NAMES["right"])
    rows = {n: record(n, data[n]) for n in sets}
    profile = {n: check(n, side=True) for n in sets[:4]}
    body = {view: matched(names) for view, names in NAMES.items()}
    text = encode(dict(sheet=profile, body=body))
    exact(ROOT / "one-feature.json", text, True)
    for group in (profile, *body.values()):
        print({k: row["12"] for k, row in group.items()})
    docs = {
        "edges.json": text,
        "Readme.txt": (
            "One-feature design review · stock Krea 2 Turbo · seed 707\n\n"
            "U0 and U5 change just the seat phrase on a soft text mask. U3 and U8 are design choices. "
            "Each of these four-view sheets was prompted as one image, without a photograph or pose guide.\n\n"
            "For separate cameras, compare dttrim, dta0, dtround. Only the rear projection of the 3D guide changes. "
            "Rightquarter is a 45 degree diagonal. Right is a profile. No 2D image edits were used. "
            "All inputs are synthetic depth maps. These six trials use Patil's depth adapter.\n\n"
            "Edges are horizontal pixel coordinates of the teal clothing at colour thresholds 9, 12, 16. "
            "Smaller shortsRear means more rear projection in these right-facing views. "
            "Compare like framings only. Camera, fabric and stance all affect these estimates. "
            "These images are for fitting and do not establish true shape or character approval.\n"
        ).encode(),
    }
    archive(ROOT.parent / "Orla-one-feature.zip", list(sets), rows, True, docs)


if __name__ == "__main__":
    main()
