"""Use two additional points at a common height for a very oblique street."""

import math

import cv2
import numpy as np

from .project import Plate, anchors


def rectify(image, controls, dividers):
    """Measure a planar run on the original image, preserving the inverse mapping."""
    from .trace import divisions

    start, end = anchors(image, controls)
    mark = controls["datum"]
    if (
        controls["projection"] != "perspective"
        or "curve" in controls
        or not isinstance(mark, dict)
        or set(mark) != {"height", "top"}
    ):
        raise ValueError("Use one perspective and supply datum height and top points")
    h, w = image.shape[:2]
    scale = w / controls.get("markup_width", w)
    height = float(mark["height"])
    line = np.float64(mark["top"]) * scale
    if (
        not 0.5 <= height <= Plate.top
        or line.shape != (2, 2)
        or not (np.all(line >= 0) and np.all(line <= [w, h]))
        or line[0, 0] >= line[1, 0]
        or np.any(line[:, 1] + 8 >= [start[1], end[1]])
    ):
        raise ValueError("Mark two points at the same height over the ground endpoints")
    rect = np.float32([start, end, line[1], line[0]])
    if not cv2.isContourConvex(rect):
        raise ValueError("Check the order of the four marks")
    span = float(controls["frontage"])
    right = span * Plate.ppm
    base = Plate.top * Plate.ppm
    upper = base - height * Plate.ppm
    plate = Plate((0.0, base), (right, base), span, "flat", 0.0, 0.5, (0.0, 0.0))
    target = np.float32([[0, base], [right, base], [right, upper], [0, upper]])
    matrix = cv2.getPerspectiveTransform(rect, target)
    if not math.isfinite(np.linalg.cond(matrix)) or abs(np.linalg.det(matrix)) < 1e-11:
        raise ValueError("Perspective cannot be inverted")
    inverse = np.linalg.inv(matrix)
    corners = np.float64([[0, 0, 1], [right, 0, 1], [right, base, 1], [0, base, 1]])
    denom = corners @ inverse[2]
    if denom.min() <= 0 <= denom.max():
        raise ValueError("The projection crosses the horizon within the wall")
    u = np.float64(dividers) * scale
    if (
        np.ndim(u) != 1
        or not np.isfinite(u).all()
        or not np.all((u > start[0]) & (u < end[0]))
    ):
        raise ValueError("Mark horizontal coordinates inside the ground line")
    v = start[1] + (end[1] - start[1]) * (u - start[0]) / (end[0] - start[0])
    ground = np.stack((u, v, np.ones_like(u)), axis=1) @ matrix.T
    points = ground[:, 0] / (ground[:, 2] * plate.ppm)
    cuts = divisions([0, *points, span], span)
    flat = cv2.warpPerspective(image, matrix, (round(right), round(base)))
    record = dict(
        matrix=matrix.tolist(), inverse=inverse.tolist(), source_px=[w, h], datum=mark
    )
    return plate, cuts, record, flat
