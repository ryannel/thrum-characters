"""Visible upper enamel edge repeatability on a fixed, registered crop.

Positive displacement is down the picture. No lateral adjustment, mesh
constraint, 3D correspondence claim or vote from a fully concealed edge.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class Edge:
    y: np.ndarray
    valid: np.ndarray

    def __post_init__(self):
        if (
            self.y.ndim != 1
            or self.valid.shape != self.y.shape
            or self.valid.dtype != bool
            or not np.isfinite(self.y).all()
        ):
            raise ValueError("Check edge")


def lower_boundary(image, upper, opening, *, expand=11, blur=1.35):
    """Use a class to locate a band, then measure its strongest brightness drop.

    A stray classification of a rear lower molar can be below the true top
    row, in the same column. Reject detached specks and components starting
    below the centre of the aperture before selecting the search band.
    """
    shape = image.shape[:2]
    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or min(shape) < 32
        or not 1 <= expand <= 20
        or not 0.5 <= blur <= 4
    ):
        raise ValueError("Check photograph or support")
    for g in (upper, opening):
        if (
            g.possible.shape != shape
            or g.likely.shape != shape
            or g.likely.dtype != bool
            or g.possible.dtype != bool
            or np.any(g.likely & ~g.possible)
        ):
            raise ValueError("Use common nested evidence")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype("f")
    signal = -gaussian_filter(gray, (blur, 1.3), order=(1, 0))
    y = np.arange(shape[0])[:, None]
    n, ids, stat, _ = cv2.connectedComponentsWithStats(upper.likely.astype("B"))
    keep = np.zeros(n, bool)
    if n > 1 and opening.likely.any():
        middle = np.median(np.nonzero(opening.likely)[0])
        keep[1:] = (stat[1:, 4] >= max(40, stat[1:, 4].max() * 0.08)) & (
            stat[1:, 1] < middle
        )
    base = (keep[ids] * y).max(0)
    peaks = np.argmax(np.where(abs(y - base) <= expand, signal, -np.inf), axis=0)
    pp = peaks.clip(12, shape[0] - 13)
    x = np.arange(len(pp))
    a = gray[pp - 5, x]
    b = gray[pp + 5, x]
    valid = (
        (peaks == pp)
        & (base > 0)
        & (a - b > 22)
        & (signal[pp, x] > 5.0)
        & (b < a * 0.77)
        & (a >= 65)
        & opening.possible[pp + 3, x]
        & upper.possible[pp - 4, x]
    )
    return Edge(pp, valid)


def difference(reference, live, *extra, minimum=24):
    """Match fixed columns, optionally restrict to common support of all edits."""
    if minimum < 1 or any(p.y.shape != reference.y.shape for p in (live, *extra)):
        raise ValueError("Check width or threshold")
    use = np.logical_and.reduce([item.valid for item in (reference, live, *extra)])
    delta = live.y[use].astype(float) - reference.y[use]
    info = dict(
        columns=int(len(delta)),
        fraction=len(delta) / max(1, int(reference.valid.sum())),
        visible=int(live.valid.sum()),
        eligible=bool(len(delta) >= minimum),
    )
    if len(delta):
        info.update(
            median=float(np.median(delta)),
            low=float(np.quantile(delta, 0.1)),
            high=float(np.quantile(delta, 0.9)),
            p90=float(np.quantile(abs(delta), 0.9)),
        )
    return info
