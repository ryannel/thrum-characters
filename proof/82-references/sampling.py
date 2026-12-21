"""Measure effective sampling, guide consistency and the effect of 2x colour reduction."""

import argparse
import json
from bank import REVIEW, read
from reference_views import load
from likeness import anchors, contrast, ANGLES
from texture import cheek, compare, rgb, sample
from recipe import DEVELOPMENT, TEST


def projected_size(height, full, close, parts):
    """Report nominal frontal length per pixel, not optical resolution."""
    mm = 1000 * height / full["box"][3]
    return dict(
        body=round(mm, 4),
        bodyFields=round(mm * 2, 4),
        head=round(mm * full["face"]["pupil"] / close["face"]["pupil"], 4),
        hand=round(parts["projectedHandMm"] / parts["detailWrist"]["length"], 4),
        foot=round(parts["projectedFootMm"] / parts["detailFootPx"], 4),
    )


def reduced(row, face):
    # The body field colour comes from a 2x box average. Register with exactly
    # the original landmarks so another landmark fit cannot change the comparison.
    meta = dict(
        face,
        eyes=[(x + 0.5) / 2 - 0.5 for x in face["eyes"]],
        pupil=face["pupil"] / 2,
        mouth=face["mouth"] / 2,
    )
    image = rgb(row["frames"]["Front"])
    return dict(face=meta, cheeks=[cheek(image, meta, k) for k in (-1, 1)])


def assess(name, bank):
    stamp = read(REVIEW / "catalog.json")[name]["contour"]["review"]
    wrapper = load(stamp)
    report = load(wrapper["report"])
    if wrapper["name"] != name or report["name"] != name:
        raise ValueError("Mismatched report")
    head, body, field = [load(report["keys"][k]) for k in report["roles"][:3]]
    if any(w != 2 * v for w, v in zip(body["size"], field["size"], strict=True)):
        raise ValueError("Expected 2x registration")
    primary = sample(body)
    detail = sample(head)
    half = reduced(field, primary["face"])
    before = compare(detail, primary)
    if before != report["metrics"]["cheeks"]:
        raise ValueError("Original sample changed")
    test = contrast(body, bank)
    choice = {}
    for angle in ANGLES:
        scores = {n: m["structure"] for n, m in test[angle].items()}
        if scores[name] != report["metrics"]["faces"][angle]:
            raise ValueError("Unexpected facial comparison")
        others = {k: v for k, v in scores.items() if k != name and v is not None}
        runner = max(others, key=others.get) if others else None
        gap = (
            round(scores[name] - others[runner], 4)
            if scores[name] is not None and runner
            else None
        )
        choice[angle] = dict(
            own=scores[name],
            closestAlternative=runner,
            gap=gap,
            available=len(others),
            scores=scores,
        )
    return dict(
        set=stamp,
        report=wrapper["report"],
        mmPerPixel=projected_size(
            report["height"],
            body["frames"]["Front"],
            head["frames"]["Front"],
            report["metrics"]["parts"],
        ),
        guide=choice,
        headToBody=before["correlation"],
        headToHalf=compare(detail, half)["correlation"],
        bodyToHalf=compare(primary, half)["correlation"],
        oppositeCheek=before["opposite"],
        downsampledGuide=before["downsample"],
        medianCheekDifference=before["rgbDelta"],
    )


def measure(names):
    bank = anchors(names)
    return {n: assess(n, bank) for n in names}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", choices=DEVELOPMENT + TEST, nargs="+")
    args = cli.parse_args()
    print(json.dumps(measure(args.names), indent=2))
