"""Identify the body patch blocking another patch in a fixed review camera."""

from dataclasses import dataclass
import numpy as np


def majority(codes, faces):
    z = np.asarray(codes)
    t = np.asarray(faces)
    if (
        t.ndim != 2
        or t.shape[1] != 3
        or t.dtype.kind not in "ui"
        or not len(t)
        or z.ndim != 1
        or z.dtype.kind not in "ui"
        or t.min() < 0
        or t.max() >= len(z)
    ):
        raise ValueError("Check surface codes")
    a, b, c = z[t].T
    # In a three-way tie choose the smallest code, invariant to cyclic order.
    return np.where(
        (a == b) | (a == c), a, np.where(b == c, b, np.minimum(a, np.minimum(b, c)))
    )


@dataclass(frozen=True)
class Visibility:
    field: np.ndarray
    blocked: np.ndarray
    rows: dict


def measure(full, solo, codes, include, names, pitch):
    """solo contains indices into only the retained faces. Reindex before
    intersecting. The denominator is what would be visible at this angle.
    Hidden by one's own lip or nose is different from hidden by a hand.
    """
    full, solo, codes, include = map(np.asarray, (full, solo, codes, include))
    if (
        full.shape != solo.shape
        or full.ndim != 2
        or not full.size
        or full.dtype.kind != "i"
        or solo.dtype.kind != "i"
        or not 0 < pitch < 100.0
        or codes.ndim != 1
        or not len(codes)
        or codes.dtype.kind not in "iu"
        or include.shape != codes.shape
        or include.dtype != bool
        or not np.any(include)
        or len(names) != len(set(names))
        or codes.min() < 0
        or codes.max() >= len(names)
        or full.min() < -1
        or solo.min() < -1
        or full.max() >= len(codes)
        or solo.max() >= include.sum()
    ):
        raise ValueError("Check isolated and full rays")
    support = solo >= 0
    if np.any(support & (full < 0)):
        raise ValueError("Missing complete-scene hits")
    field = np.where(support, codes[include][solo].astype(np.int64), -1)
    blocked = support & ~include[full]
    count = np.bincount(field[support], minlength=len(names))
    bins = len(names)
    overlap = np.bincount(
        field[blocked].astype(np.int64) * bins + codes[full[blocked]].astype(np.int64),
        minlength=bins * bins,
    ).reshape(bins, bins)
    rows = {}
    for i, total in enumerate(count):
        if not total:
            continue
        n = overlap[i].sum()
        rows[str(names[i])] = dict(
            samples=int(total),
            available=float(total * pitch * pitch),
            covered=float(n * pitch * pitch),
            fraction=float(n / total),
            blockers={
                str(names[j]): int(overlap[i, j]) for j in np.flatnonzero(overlap[i])
            },
        )
    return Visibility(field, blocked, rows)
