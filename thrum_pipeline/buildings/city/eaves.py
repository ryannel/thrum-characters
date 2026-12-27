"""Use long horizontal trim above the top floor to reject windows on a pitched roof."""

import cv2
import numpy as np


def cornice_bands(config, pixels, count):
    ppm = config["ppm"]
    image = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY).astype(np.float32)
    offset = max(1, round(0.04 * ppm))
    variation = np.abs(np.roll(image, offset, axis=0) - np.roll(image, -offset, axis=0))
    variation = cv2.dilate(
        variation, np.ones((max(1, round(0.065 * ppm)), 1), np.uint8)
    )

    def strength(section, visible, low, high):
        a, b = [max(0, round(len(section) - ppm * z)) for z in (high, low)]
        if b <= a or np.mean(visible[a:b]) < 0.85:
            return None
        fraction = np.mean((section[a:b] > 20) & visible[a:b], axis=1)
        return round(float(np.sum(fraction > 0.71) / ppm), 4)

    result = []
    for j, (left, right) in enumerate(zip(config["cuts_m"], config["cuts_m"][1:])):
        span = slice(round((left + 0.36) * ppm), round((right - 0.36) * ppm))
        slab = variation[:, span]
        known = count[:, span] > 0
        low = strength(slab, known, 9.34, 10.96)
        high = strength(slab, known, 11.86, 14.18)
        # Evidence of a low cornice and no long upper trim against a fully
        # observed sky. A masked or clipped roof is left for a reviewer.
        short = (
            low is not None
            and low >= 0.21
            and high is not None
            and high < 0.135
            and config["height"] >= 14.18
        )
        result.append(
            dict(
                lot=f"M{j + 1:02}",
                lower_run_m=low,
                upper_run_m=high,
                exclude_rooftop=short,
            )
        )
    return result


def filtered(config, pixels, count, raw):
    evidence = cornice_bands(config, pixels, count)
    omitted = []

    def keep(row):
        col = np.searchsorted(config["cuts_m"], (row[0] + 0.5) / config["ppm"]) - 1
        roof = (len(pixels) - row[1] - 0.5) / config["ppm"] >= 10.2
        if 0 <= col < len(evidence) and evidence[col]["exclude_rooftop"] and roof:
            omitted.append(dict(lot=evidence[col]["lot"], box=row))
            return False
        return True

    obs = {method: [row for row in rows if keep(row)] for method, rows in raw.items()}
    return obs, dict(bands=evidence, excluded=omitted)
