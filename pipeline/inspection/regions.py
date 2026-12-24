"""Anatomical reporting regions fixed by the neutral identity, independent of candidates."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Regions:
    ids: np.ndarray
    names: tuple
    anchor: np.ndarray

    def areas(self):
        for i, k in enumerate(self.names, 1):
            yield k, self.ids == i


def head_regions(positions, valid, mouth, eyes):
    # Positive x is the subject's left. Infer scale from both orbits and the
    # vertical nose-to-mouth distance, so the spatial bins follow the subject.
    width = np.linalg.norm(eyes[1] - eyes[0])
    height = eyes[:, 1].mean() - mouth[1]
    if not (43.0 < width < 91.0 and 40.0 < height < 95.0):
        raise ValueError("Check portrait scale")
    x, y, z = np.moveaxis(
        (positions - mouth) * [63.0 / width, 67.0 / height, 63.0 / width], -1, 0
    )
    a = abs(x)
    keep = valid & (y > -104.0)
    ids = np.zeros_like(valid, dtype="u1")
    names = []

    def label(k, where, paired=True):
        for side, select in (
            [("L", x >= 0.0), ("R", x < 0.0)] if paired else [("", True)]
        ):
            names.append(k + ("." + side if side else ""))
            ids[keep & where & select & (ids == 0)] = len(names)

    label("neck", y < -52.0)
    label("ear", (z < -108.0) & (a > 58.0) & (y > 11.0) & (y < 88.0))
    label("cranium", (z < -105.0) | (y > 131.0), False)
    label("temple", (a > 49.0) & (y >= 75.0) & (y <= 116.0))
    label("forehead", y > 92.0)
    label("brow", (y >= 76.0) & (a < 50.0))
    label("outer_eye", (a > 43.0) & (a <= 60.0) & (y >= 55.0) & (y < 77.0))
    label("lid", (y >= 59.0) & (y < 76.0) & (a >= 13.0) & (a < 46.0))
    label("lower_lid", (y >= 50.0) & (y < 59.0) & (a > 14.0) & (a < 46.0))
    label(
        "nose",
        (a < 15.0 + 0.16 * np.maximum(0.0, 39.0 - y)) & (y >= 17.0) & (y < 76.0),
        False,
    )
    label("malar", (a < 55.0) & (y >= 27.0) & (y < 61.0))
    label("masseter", (a > 49.0) & (y < 55.0) & (y >= -22.0))
    label("lip", (y >= -16.0) & (y <= 15.0) & (a < 23.0))
    label("corner", (y >= -10.0) & (y < 14.0) & (a >= 23.0) & (a < 33.0))
    label("nasolabial", (y >= 4.0) & (y < 28.0) & (a >= 14.0) & (a < 38.0))
    label("chin", (y < -16.0) & (a < 24.0), False)
    label("mandible", y < -18.0)
    label("cheek", np.ones_like(keep))
    # Constrain only one additive depth offset per exposure. Exclude the
    # forehead, brows and lower bridge so a raised brow remains observable.
    anchor = keep & (
        ((y >= 130.0) & (y < 159.0)) | ((z < -92.0) & (y > 25.0) & (y < 110.0))
    )
    return Regions(ids, tuple(names), anchor)
