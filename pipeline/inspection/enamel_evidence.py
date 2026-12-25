"""Audit material and instance evidence on the same rays before fitting an arch."""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class Rays:
    positive: np.ndarray
    labels: np.ndarray
    excluded: np.ndarray

    def __post_init__(self):
        p, q, r = self.positive, self.labels, self.excluded
        if (
            p.ndim != 2
            or q.shape != p.shape
            or r.shape != p.shape
            or not p.any()
            or p.dtype != bool
            or r.dtype != bool
            or q.dtype.kind not in "iu"
            or (p & r).any()
            or (q[~p] != 0).any()
            or q.min() < -7
            or q.max() > 7
        ):
            raise ValueError("Check positive and excluded rays or crown indices")

    def compare(self, rendered):
        if (
            rendered.shape != self.labels.shape
            or rendered.dtype.kind not in "iu"
            or rendered.min() < -7
            or rendered.max() > 7
        ):
            raise ValueError("Check rendered upper IDs")
        marked = self.labels != 0
        present = rendered != 0
        wrong = marked & (self.labels != rendered)
        return dict(
            n=int(self.positive.sum()),
            absent=int((self.positive & ~present).sum()),
            excluded=int(self.excluded.sum()),
            intrusion=int((self.excluded & present).sum()),
            labelled=int(marked.sum()),
            wrong=int(wrong.sum()),
            other=int((wrong & present).sum()),
        )

    def loss(self, rendered, importance=1.0, outside=1.0):
        result = self.compare(rendered)
        return (
            result["absent"]
            + outside * result["intrusion"]
            + importance * result["wrong"]
        ) / result["n"]


def pixels(positive, raw, negative, proposals, *, guard=0):
    """Trust IDs only on a positive material reading. Censor disputed negatives."""
    if (
        proposals.shape != positive.shape
        or proposals.dtype != bool
        or not isinstance(guard, int)
        or not 0 <= guard <= 15
        or negative.dtype != bool
        or positive.dtype != bool
        or raw.dtype.kind not in "iu"
        or negative.shape != positive.shape
        or raw.shape != positive.shape
        or (positive & negative).any()
    ):
        raise ValueError("Invalid image agreement map")
    disputed = (raw != 0) | proposals
    if guard:
        disputed = cv2.dilate(
            disputed.astype("B"),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (guard * 2 + 1,) * 2),
        ).astype(bool)
    return Rays(positive, np.where(positive, raw, 0), negative & ~disputed)


def shift(q, dx, dy):
    """Translate a prediction for a diagnostic control. No wrapping."""
    if q.ndim != 2 or not (isinstance(dx, int) and isinstance(dy, int)):
        raise ValueError("Check offsets")
    h, w = q.shape
    dest = np.zeros_like(q)
    if abs(dx) < w and abs(dy) < h:
        dest[max(0, dy) : min(h, h + dy), max(0, dx) : min(w, w + dx)] = q[
            max(0, -dy) : min(h, h - dy), max(0, -dx) : min(w, w - dx)
        ]
    return dest


def field(obs, rendered, radius, *, importance=1.0, outside=1.0):
    """Loss for every translation of a rendered label array within a square.

    A test of the necessary image displacement, not a local alignment
    permitted in the sculpt. Unobserved material does not affect the loss.
    """
    if not (
        isinstance(radius, int)
        and 1 <= radius <= 250
        and 0 <= importance <= 8
        and 0 <= outside <= 8
    ):
        raise ValueError("Check window or weights")
    obs.compare(rendered)

    def cross(a, b):
        y, x = np.nonzero(a)
        if not len(x):
            return 0.0
        i, j = y.min(), y.max() + 1
        k, l = x.min(), x.max() + 1
        template = a[i:j, k:l].astype("f")
        plane = np.pad(b.astype("f"), radius)[i : j + 2 * radius, k : l + 2 * radius]
        return np.rint(
            cv2.matchTemplate(plane, template, cv2.TM_CCORR)[::-1, ::-1]
        ).astype(float)

    present = rendered != 0
    count = int(obs.positive.sum())
    marked = int(np.sum(obs.labels != 0))
    score = (
        count - cross(obs.positive, present) + outside * cross(obs.excluded, present)
    )
    if importance:
        same = 0.0
        for k in np.unique(obs.labels):
            if k:
                same += cross(obs.labels == k, rendered == k)
        score += importance * (marked - same)
    grid = score / count
    if not np.isclose(
        grid[radius, radius],
        obs.loss(rendered, importance, outside),
        atol=1.0e-8,
        rtol=0.0,
    ):
        raise ValueError("Correlation disagrees with direct loss")
    return grid


def minimum(grid):
    if (
        grid.ndim != 2
        or len(grid) != grid.shape[1]
        or not len(grid) % 2
        or not np.isfinite(grid).all()
    ):
        raise ValueError("Expected finite centred loss")
    k = len(grid) // 2
    y, x = np.where(grid == grid.min())
    u = np.argmin((x - k) ** 2 + (y - k) ** 2)
    return int(x[u] - k), int(y[u] - k)
