"""Check the first draw without projecting a different person's pose onto it."""

import argparse
from contextlib import redirect_stdout
import json
import sys
import cv2
import numpy as np
import bank
from reference_views import load, mask, garment
from texture import rgb, correlation
from likeness import face_data, region, ANGLES, contrast
from turns import reflection

TITLES = {
    "mannequin": "Illustrated resin mannequin · no attachments",
    "regions": "Local blue regions · no attachments",
    "words": "Text only · no attachments",
    "headonly": "Eight head tiles · no body",
}


def sizes(binary):
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype("uint8"))
    return sorted(
        (int(n) for n in stats[1:, -1] if n >= binary.size * 0.0005), reverse=True
    )


def dot_centres(image, box, fraction):
    """Large, dark round marks in a native 8K turn. Dimensions in tile pixels."""
    x, y, w, h = box
    left = round(x + w / 2 - 0.102 * h)
    top = round(y + (fraction - 0.037) * h)
    crop = image[
        top : top + round(0.074 * h), left : left + round(0.204 * h), 1
    ].astype("f")
    dark = cv2.GaussianBlur(crop, (0, 0), 12) - crop > 33
    _, _, stats, points = cv2.connectedComponentsWithStats(dark.astype("uint8"))
    return [
        [round(left + px), round(top + py), int(area)]
        for (_, _, width, height, area), (px, py) in zip(stats[1:], points[1:])
        if 110 <= area <= 800
        and 0.35 < width / height < 2.1
        and area / (width * height) > 0.45
    ]


def marker(frame, illustrated):
    colour = rgb(frame)
    m = mask(frame)
    blue = garment(colour, m)
    x, y, w, h = frame["box"]

    def section(lo, hi):
        return blue[round(y + lo * h) : round(y + hi * h), x : x + w]

    sample = dict(
        upper=sizes(section(0.15, 0.38)),
        lower=sizes(section(0.38, 0.64)),
        warm=frame["skin"],
        margin=frame["margin"],
    )

    if illustrated:
        sample["chestDots"] = dot_centres(colour, frame["box"], 0.23)
        sample["hipDots"] = dot_centres(colour, frame["box"], 0.45)
    return sample


def assess(row, head):
    data = {a: face_data(row, a) for a in ANGLES}
    reflected = {}
    for a, b in (("L 45", "R 45"), ("R 45", "L 45")):
        f, patch = data[b]
        if patch is None or data[a][1] is None:
            reflected[a] = None
            continue
        im = rgb(row["frames"][b])
        other = region(np.ascontiguousarray(im[:, ::-1]), reflection(f, im.shape[1]))
        reflected[a] = (
            round(correlation(data[a][1], other), 4) if other is not None else None
        )
    samples = {
        a: marker(f, row["role"] == "mannequin") for a, f in row["frames"].items()
    }
    reference = {"orla": {a: face_data(head, a) for a in ANGLES}}
    compare = contrast(row, reference)
    return dict(
        source=row["inputs"]["files"]["colour"],
        parent=row["inputs"].get("parent"),
        outline=row["stats"],
        opposite=reflected,
        headSimilarity={a: v["orla"]["structure"] for a, v in compare.items()},
        meanWarm=round(float(np.mean([v["warm"] for v in samples.values()])), 5),
        views=samples,
    )


def run(roles, intake):
    bank.LOCK = bank.HERE / "cut-sources.json"
    for role in roles:
        bank.LAYOUT[role] = (4, 2)
        bank.NAMES[role] = bank.ORBIT[:8]
        bank.TITLES[role] = TITLES[role]
        if intake:
            from direct import plan

            expected, _ = plan("orla", role)
            if bank.read(bank.receipt("orla", role) / "submission.json") != expected:
                raise ValueError("Unmatched input")
            bank.register("orla", role)
    bank.publish(["orla"], only=roles)
    index = bank.read(bank.REVIEW / "catalog.json")["orla"]
    head = load(index["head"]["key"])
    return {
        role: assess(load(index[role]["key"]), head)
        for role in ["contour", "hip", *roles]
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("roles", nargs="+", choices=TITLES)
    cli.add_argument("--intake", action="store_true")
    args = cli.parse_args()
    with redirect_stdout(sys.stderr):
        result = run(args.roles, args.intake)
    print(json.dumps(result, indent=2, allow_nan=False))
