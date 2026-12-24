"""Audit rays that imply both solid upper enamel and exposed oral cavity.

The first picture must show bright enamel. The second must show a dark,
open site below a verified enamel edge. Masks describe evidence only.
Teeth hidden under lips or touching the lower teeth carry no negative vote.
"""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter
import cv2


@dataclass(frozen=True)
class Rays:
    solid: np.ndarray
    open: np.ndarray
    edge: np.ndarray
    eligible: np.ndarray


def classify(rgb, inside, mask, outside, *, blur=1.5, depth=5):
    """Use a candidate bottom contour, then independently check native light."""
    if (
        rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < 24
        or any(
            m.shape != rgb.shape[:2] or m.dtype != bool for m in (inside, mask, outside)
        )
        or not 0.6 <= blur <= 3.0
        or not 3 <= depth <= 9
        or np.any(inside & outside)
    ):
        raise ValueError("Check original image and certain regions")
    l = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    signal = -gaussian_filter(l, (blur, 1.3), order=(1, 0))
    y = np.arange(mask.shape[0])[:, None]
    e = np.where(mask, y, 0).max(0)
    near = np.abs(y - e) <= 6
    py = np.argmax(np.where(near, signal, -np.inf), axis=0)
    padded = np.clip(py, 10, mask.shape[0] - 11)
    u = np.arange(len(py))
    score = signal[padded, u]
    above = padded - depth
    below = padded + depth
    bright = l[above, u]
    dark = l[below, u]
    valid = (
        (py == padded)
        & (score > 6)
        & inside[above, u]
        & outside[below, u]
        & (dark < bright * 0.7)
    )
    cavity = outside & (l < 120.0) & (y > py) & (y < py + 45) & valid
    return Rays(inside & (l > 132.0), cavity, py, valid)


def distance(m):
    if m.ndim != 2 or m.dtype != bool or min(m.shape) == 0:
        raise ValueError("Expected binary image")
    # An out-of-frame pixel cannot add support.
    pad = np.pad(m, 1, constant_values=False)
    return cv2.distanceTransform(pad.astype("B"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
        1:-1, 1:-1
    ]


def assess(solid, cavity):
    """Report the correspondence conflict and a conservative centre.

    Radius here is the distance to the nearest pixel *centre* outside
    either supporting mask. Do not equate the pixel count with independent
    measurements, or convert to mm without a camera.
    """
    if solid.shape != cavity.shape:
        raise ValueError("Registration dimensions")
    r = np.minimum(distance(solid), distance(cavity))
    y, x = np.unravel_index(r.argmax(), r.shape)
    return dict(
        enamel=int(solid.sum()),
        cavity=int(cavity.sum()),
        shared=int((r > 0).sum()),
        core=int((r > 3).sum()),
        margin=float(r[y, x]),
        point=[int(x), int(y)] if r[y, x] > 0 else None,
    )
