"""Find repeated multi-pane sash frames even when sky reflections obscure the glass."""

import numpy as np
import cv2
from scipy.ndimage import maximum_filter


def candidates(im, ppm):
    scale = 32
    gray = cv2.resize(
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
        None,
        fx=scale / ppm,
        fy=scale / ppm,
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    dx = np.clip(np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) / 230, 0, 1)
    dy = np.clip(np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)) / 230, 0, 1)

    def soft(a):
        return cv2.GaussianBlur(cv2.dilate(a, np.ones((3, 3), np.uint8)), (3, 3), 0.84)

    x, y = map(soft, (dx, dy))
    hit = np.zeros_like(gray)
    width = np.zeros_like(gray)
    height = np.zeros_like(gray)
    for h in range(36, 69, 4):
        vert = cv2.blur(x, (1, h - 5))
        for w in range(22, 46, 3):
            horiz = cv2.blur(y, (w - 5, 1))
            outer = cv2.blur(y, (w + 8, 1))

            def up(a, z):
                return np.roll(a, z, 0)

            def side(a, s):
                return np.roll(a, s, 1) + np.roll(a, -s, 1)

            score = (
                side(vert, w // 2) * 1.12
                + side(vert, w // 6) * 0.52
                + horiz * 0.85
                + up(horiz, h // 2) * 0.74
                + up(outer, -h // 2) * 1.26
                + (up(horiz, h // 4) + up(horiz, -h // 4)) * 0.31
                - side(vert, w // 2 + 9) * 0.54
                - up(outer, -h // 2 - 9) * 0.52
                - up(outer, h // 2 + 9) * 0.3
            )
            # Larger panes on lower floors.
            goal = np.interp(
                np.arange(len(gray)),
                [len(gray) - 11 * scale, len(gray) - 8 * scale, len(gray) - 5 * scale],
                [42, 50, 59],
            )
            score -= 0.00135 * (goal[:, None] - h) ** 2
            ok = score > hit
            hit[ok] = score[ok]
            width[ok] = w
            height[ok] = h
    locs = np.argwhere((maximum_filter(hit, (44, 54)) == hit) & (hit > 4.48))
    result = []
    for a, b in locs:
        result.append(
            (
                *(
                    int(round(v * ppm / scale))
                    for v in (b, a, width[a, b], height[a, b])
                ),
                float(hit[a, b]),
            )
        )
    return result


def frames(image, cuts, band, grade, length):
    ppm = (cuts[-1] - cuts[0]) / length
    hits = candidates(image[:grade], ppm)
    boxes = []
    for x, y, w, h, score in sorted(hits, key=lambda hit: -hit[4]):
        if y + h / 2 >= band or grade - y > 12.58 * ppm:
            continue
        if any(
            abs(x - u) < 0.82 * ppm and abs(y - v) < 1.36 * ppm for u, v, _, _ in boxes
        ):
            continue
        boxes.append((x, y, w, h))
    return ppm, [(x - w // 2, y - h // 2, w, h) for x, y, w, h in boxes]
