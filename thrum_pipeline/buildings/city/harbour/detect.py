"""Use the frozen local CMP baseline on overlapping image patches."""

import math
import cv2
import numpy as np
from .project import anchors

MIN_SCORE = 0.4


def scan(model, image, target_width, passes):
    from ..research.benchmark import proposals, pool

    h, w = image.shape[:2]
    scale = min(1.0, target_width / w)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    width = image.shape[1]
    result = []
    for step in passes:
        n = max(1, math.ceil(width / step))
        boxes = []
        for i in range(n):
            x0, x1 = round(i * width / n), round((i + 1) * width / n)
            left, right = max(0, x0 - 115), min(width, x1 + 115)
            _, rect = proposals(model, image[:, left:right])
            rect[:, [0, 2]] += left
            middle = (rect[:, 0] + rect[:, 2]) * 0.5
            boxes.append(rect[(middle >= x0) & (middle < x1)])
        result.append(np.concatenate(boxes))
    r = pool(result)
    r[:, :4] /= scale
    return r


def detect(image, control, model):
    a, b = anchors(image, control)
    span = b[0] - a[0]
    x = max(int(a[0] - 0.06 * span), 0)
    y = max(int(min(a[1], b[1]) - span * min(1.7, 23 / control["frontage"] * 1.25)), 0)
    region = image[y : math.ceil(max(a[1], b[1])), x : math.ceil(b[0] + 0.06 * span)]
    boxes = scan(
        model, region, round(min(3200, max(780, control["frontage"] * 30))), (540, 720)
    )
    boxes[:, [0, 2]] += x
    boxes[:, [1, 3]] += y
    return boxes


def projected(image, plate, model):
    region = image[round(max(0, plate.top - 21) * plate.ppm) :, :]
    rows = scan(model, region, round(plate.span * 36), (530, 780))
    rows[:, [1, 3]] += image.shape[0] - region.shape[0]
    return rows


def network(path):
    import torch
    from ..research.window_net import load

    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    return load(path)


def rects(rows, plate):
    x, y, u, v, p = np.asarray(rows).T
    return np.stack(
        (
            (x + u) * 0.5 / plate.ppm,
            plate.top - (y + v) * 0.5 / plate.ppm,
            (u - x) / plate.ppm,
            (v - y) / plate.ppm,
            p,
        ),
        axis=1,
    ).astype(float)


def proposal_preview(image, rows, path):
    screen = image.copy()
    for x, y, u, v, p in rows:
        if p < 0.18:
            continue
        color = (56, 247, 99) if p >= MIN_SCORE else (59, 90, 246)
        cv2.rectangle(
            screen, (round(x), round(y)), (round(u), round(v)), color, 2, cv2.LINE_AA
        )
    cv2.imwrite(str(path), screen)
