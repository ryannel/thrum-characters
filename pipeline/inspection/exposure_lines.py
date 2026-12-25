"""Sample fixed image columns through the oral aperture and both dental rows.

All runs are [start, stop) in the image, positive down. The aperture and
candidate crown are read separately before deriving their relative exposure.
"""

from dataclasses import dataclass
import numpy as np


def stations(mask, step, width=10.0):
    if (
        mask.ndim != 2
        or mask.dtype != bool
        or not np.isfinite([step, width]).all()
        or step <= 0
        or width < step * 4
    ):
        raise ValueError("Check aperture and pitch")
    x = np.nonzero(mask)[1]
    if len(x) < 20:
        raise ValueError("No reference aperture")
    left, right = np.percentile(x, [1.0, 99.0])
    center = 0.5 * (left + right)
    columns = np.flatnonzero(
        abs(np.arange(mask.shape[1]) - center) * step < width * 0.5
    )
    if len(columns) < 4 or columns[0] == 0 or columns[-1] == mask.shape[1] - 1:
        raise ValueError("Insufficient column coverage")
    return columns


@dataclass(frozen=True)
class Extent:
    start: np.ndarray
    stop: np.ndarray
    count: np.ndarray

    @classmethod
    def read(cls, mask, cols, step):
        cols = np.asarray(cols)
        if (
            mask.ndim != 2
            or mask.dtype != bool
            or not np.isfinite(step)
            or step <= 0.0
            or cols.ndim != 1
            or cols.dtype.kind not in "ui"
            or not len(cols)
            or cols.min() < 0
            or cols.max() >= mask.shape[1]
            or np.any(cols[1:] <= cols[:-1])
        ):
            raise ValueError("Check mask, sample list and spacing")
        p = mask[:, cols]
        n = p.sum(0)
        first = np.where(n > 0, p.argmax(0), np.nan)
        end = np.where(n > 0, len(p) - p[::-1].argmax(0), np.nan)
        return cls(first * step, end * step, n * step)


def cross(masks, cols, step):
    if (
        not {"whole", "opening", "upper", "lower"}.issubset(masks)
        or len({v.shape for v in masks.values()}) != 1
    ):
        raise ValueError("Check common layer grid")
    spans = {k: Extent.read(v, cols, step) for k, v in masks.items()}
    mouth = spans["opening"]
    top = spans["upper"]
    bottom = spans["lower"]
    outer = spans["whole"]
    result = dict(
        top=mouth.start,
        bottom=mouth.stop,
        opening=mouth.stop - mouth.start,
        upper_lip=mouth.start - outer.start,
        lower_lip=outer.stop - mouth.stop,
        upper_start=top.start,
        upper_tip=top.stop,
        lower_tip=bottom.start,
        lower_stop=bottom.stop,
        above=top.start - mouth.start,
        below=mouth.stop - bottom.stop,
        upper_visible=top.count,
        lower_visible=bottom.count,
        clearance=bottom.start - top.stop,
    )
    if "gum" in spans:
        result["gum"] = spans["gum"].count
    for part, side in (("upper", "stop"), ("lower", "start")):
        name = part + "_only"
        if name in spans:
            edge = getattr(spans[name], side)
            result[part + "_raw"] = edge
            result[part + "_obscured"] = abs(edge - result[part + "_tip"])
    return result


def summarize(x):
    out = {}
    for name, v in x.items():
        valid = np.isfinite(v)
        q = (
            np.round(np.percentile(v[valid], [10.0, 50.0, 90.0]), 5).tolist()
            if valid.any()
            else [None] * 3
        )
        out[name] = dict(
            support=int(valid.sum()), n=len(v), median=q[1], low=q[0], high=q[2]
        )
    return out


def paired(a, b):
    if not a.keys() <= b.keys():
        raise ValueError("Missing predicted channels")
    if any(v.shape != b[k].shape for k, v in a.items()):
        raise ValueError("Check shared stations")
    return summarize({k: b[k] - v for k, v in a.items()})
