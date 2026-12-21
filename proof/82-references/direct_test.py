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
    "pigment": "Shaded pigment · text only",
    "photo": "Photographic turn · text only",
    "sides": "Outer hip edit · round sheet as input",
    "gap": "Clear outer hips · no attachments",
    "minimal": "Unspecified shape · no attachments",
    "round": "Circular upper masks · no attachments",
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


def upper_peaks(blue):
    """Horizontal displacement of the top 3% from each box centre, in patch widths."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(blue.astype("uint8"))
    offsets = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < blue.size * 0.0005:
            continue
        band = labels[y : y + max(1, round(0.03 * h)), x : x + w]
        middle = np.where(band == label)[1].mean()
        offsets.append((int(x), round(float((middle + 0.5) / w - 0.5), 4)))
    return [v for _, v in sorted(offsets)]


def marker(frame, illustrated, front):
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

    if front:
        sample["peakOffsets"] = upper_peaks(section(0.15, 0.38))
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
        a: marker(f, row["role"] == "mannequin", a == "Front")
        for a, f in row["frames"].items()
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


def blue_range(frame):
    """Smoothed front upper mask brightness, excluding the boundary and adjacent skin."""
    image = rgb(frame)
    blue = garment(image, mask(frame))
    x, y, w, h = frame["box"]
    region = np.s_[round(y + 0.15 * h) : round(y + 0.38 * h), x : x + w]
    interior = cv2.erode(blue[region].astype("uint8"), np.ones((25, 25), "uint8")) > 0
    if not interior.any():
        return None
    intensity = cv2.cvtColor(image[region], cv2.COLOR_RGB2GRAY).astype("f")
    values = cv2.GaussianBlur(intensity, (0, 0), 3)[interior]
    low, high = np.percentile(values, [10, 90])
    return dict(
        p10=round(float(low), 2),
        p90=round(float(high), 2),
        span=round(float(high - low), 2),
    )


def detail(row):
    """Fixed cheek windows in pupil coordinates. Contrast is not correspondence."""
    from texture import sample, BANDS, bandpass, TRIM

    face = sample(row)
    result = {}
    for key, scales in BANDS.items():
        values = [
            bandpass(c, scales)[TRIM:-TRIM, TRIM:-TRIM].std() for c in face["cheeks"]
        ]
        result[key] = round(float(np.mean(values)), 4)
    return dict(
        source=row["inputs"]["files"]["colour"],
        pupil=face["face"]["pupil"],
        contrast=result,
        blueRange=blue_range(row["frames"]["Front"]),
    )


def run(roles, intake):
    bank.LOCK = bank.HERE / "cut-sources.json"
    for role in roles:
        bank.LAYOUT[role] = (4, 2)
        bank.NAMES[role] = bank.ORBIT[:8]
        bank.TITLES[role] = TITLES[role]
        if intake:
            if role == "sides":
                from alternate import planned

                expected, _ = planned(role)
            else:
                from direct import plan

                expected, _ = plan("orla", role)
            if bank.read(bank.receipt("orla", role) / "submission.json") != expected:
                raise ValueError("Unmatched input")
            bank.register("orla", role)
    bank.publish(["orla"], only=roles)
    index = bank.read(bank.REVIEW / "catalog.json")["orla"]
    head = load(index["head"]["key"])
    results = {
        role: assess(load(index[role]["key"]), head)
        for role in ["contour", "hip", *roles]
    }
    for role in ("photo", "pigment"):
        if role not in roles:
            continue
        results[role]["detail"] = {
            k: detail(load(index[k]["key"])) for k in ("round", "sides", role)
        }
    if "sides" in roles:
        from cut_test import compare_pixels

        original = load(index["round"]["key"])
        edited = load(index["sides"]["key"])
        if edited["inputs"]["parent"] != original["inputs"]["files"]["colour"]:
            raise ValueError("Unexpected parent of the hip edit")
        results["sides"]["changes"] = compare_pixels(original, edited)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("roles", nargs="+", choices=TITLES)
    cli.add_argument("--intake", action="store_true")
    args = cli.parse_args()
    with redirect_stdout(sys.stderr):
        result = run(args.roles, args.intake)
    print(json.dumps(result, indent=2, allow_nan=False))
