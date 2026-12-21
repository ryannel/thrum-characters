"""Measure fine variation around intentional markers. No anatomy or UV inference."""

import json
import cv2
import numpy as np
from bank import HERE, REVIEW, read
from texture import rgb, correlation
from reference_views import load, mask


def triangle(dots):
    if len(dots) != 3:
        raise ValueError("Expected three visible landmarks")
    points = np.float32(sorted(dots, key=lambda p: p[1]))[:, :2]
    return np.vstack([points[0], points[1:][points[1:, 0].argsort()]])


def sample(image, front, target, inside):
    # The known three points determine all six affine parameters. Do not
    # select the warp by agreeing with any other pixel.
    matrix = cv2.getAffineTransform(front, target)
    offsets = np.mgrid[-92:93, -92:93].astype("f")[::-1].transpose(1, 2, 0)
    xy = offsets + front.mean(axis=0)
    uv = (xy @ matrix[:, :2].T + matrix[:, 2]).astype("f")
    chip = cv2.remap(image, uv, None, cv2.INTER_CUBIC)
    if np.any(uv < 2) or np.any(uv >= np.array(image.shape[::-1]) - 2):
        raise ValueError("Sample reaches an image edge")
    distance = np.linalg.norm(xy[:, :, None, :] - front, axis=-1).min(axis=2)
    valid = cv2.remap(inside, uv, None, cv2.INTER_NEAREST) > 0
    inner = (np.linalg.norm(offsets, axis=-1) < 80) & valid
    return (
        cv2.GaussianBlur(chip, (0, 0), 1.0) - cv2.GaussianBlur(chip, (0, 0), 4.0),
        inner,
        inner & (distance > 27),
    )


def study():
    ref = read(HERE / "direct.json")["mannequin"]
    code = read(REVIEW / "catalog.json")["orla"]["mannequin"]["key"]
    row = load(code)
    if ref["source"] != row["inputs"]["files"]["colour"]:
        raise ValueError("Wrong illustration")
    gray = {
        k: cv2.cvtColor(rgb(row["frames"][k]), cv2.COLOR_RGB2GRAY).astype("f")
        for k in ("Front", "L 45", "R 45")
    }
    inside = {
        k: cv2.erode(mask(row["frames"][k]).astype("uint8"), np.ones((65, 65), "uint8"))
        for k in gray
    }
    results = {}
    for name in ["chestDots", "hipDots"]:
        front = triangle(ref["views"]["Front"][name])
        first, inner, other = sample(gray["Front"], front, front, inside["Front"])
        aligned_by_angle = {}
        result = {}
        for angle, image in gray.items():
            if angle == "Front":
                # Positive control. Change the sampling but retain the same source.
                small = cv2.resize(
                    image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA
                )
                image = cv2.resize(
                    small, image.shape[::-1], interpolation=cv2.INTER_CUBIC
                )
            points = triangle(ref["views"][angle][name])
            aligned, valid, _ = sample(image, front, points, inside[angle])
            inner &= valid
            other &= valid
            aligned_by_angle[angle] = aligned
        if other.sum() < 1000:
            raise ValueError("Too few common pixels")
        for angle, aligned in aligned_by_angle.items():
            result["halfSizeControl" if angle == "Front" else angle] = dict(
                includingMarks=round(correlation(first[inner], aligned[inner]), 4),
                surrounding=round(correlation(first[other], aligned[other]), 4),
                surroundingStd=[
                    round(float(m[other].std()), 4) for m in (first, aligned)
                ],
                pixels=int(other.sum()),
            )
        results[name] = result
    return dict(key=code, comparisons=results)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
