"""Associate visible width with the right layer in a second camera.

An outer edge of one surface can appear inside the outline in another view.
Preserve the measured outline and the ordered depth jumps as separate choices.
A proposed match can slide along an edge but should not span a large measured
gap in range. No range is used here as a displacement toward the camera.
"""

from dataclasses import dataclass, field
from typing import NamedTuple
import cv2
import numpy as np
from scipy.spatial import cKDTree
from base import unit, ramp
from .occluding import outline, edges, Contour, match_outline
from .normal_fit import scalar


class Layers(NamedTuple):
    outer: Contour
    jumps: Contour


@dataclass(frozen=True, eq=False)
class Ordering:
    """Raw, registered range retained only to disambiguate image contours.

    The per-sensor cache contains thin curves, never a resized full image.
    It belongs to one camera on the native grid. A second observation
    cannot reuse its curves just because the two grids have the same size.
    """

    raw: np.ndarray
    valid: np.ndarray
    _cache: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if (
            self.raw.ndim != 2
            or self.valid.shape != self.raw.shape
            or self.valid.dtype != np.bool_
        ):
            raise ValueError("Invalid ordering grid")
        if not np.isfinite(self.raw[self.valid]).all():
            raise ValueError("Non-finite measured range")

    def at(self, c, mask, span):
        # The mask is sampled with constraints() at this fixed camera scale.
        key = (c.scale, mask.shape, span)
        if key not in self._cache:
            self._cache[key] = reduce(self.raw, self.valid, mask, c, span)
        return self._cache[key]


def boundary_rows(e, model, c, mask, z, span, *, radius=2.0, report=None, **options):
    """Use geometric outline support if no range ordering can be measured."""
    if e.ordering is not None:
        layers = e.ordering.at(c, mask, span)
        rows = associate(model, layers, c, span, report=report, **options)
        if rows is not None:
            return rows
    if report is not None:
        report["silhouetteOnly"] = True
    return match_outline(
        model, outline(mask, z, c.scale, radius=radius), c, span, **options
    )


def ordered(depth, valid, mask, scale, span, *, blur=0.021, step=0.32):
    """Use raw depth ordering, not a smoothed or filled estimate of height."""
    if scale <= 0 or span <= 0 or step <= 0 or blur < 0:
        raise ValueError("Invalid contour scale")
    use = valid & mask & np.isfinite(depth)
    # Invalid range never becomes an invented layer at zero.
    z = np.where(use, depth, np.nan)
    radius = max(1.0, blur * scale * span)
    rim = outline(mask, z, scale, radius=radius)
    breaks = edges(z, use, scale, max(span * step, 5.0 / scale))
    return Layers(rim, breaks)


def reduce(raw, valid, mask, c, span, **options):
    """Limit the footprint to observed sensor samples in the work grid."""
    size = mask.shape[::-1]
    valid = valid & np.isfinite(raw)
    weight = cv2.resize(np.float32(valid), size, interpolation=cv2.INTER_AREA)
    part = cv2.resize(
        np.float32(np.where(valid, raw, 0)), size, interpolation=cv2.INTER_AREA
    )
    z = part / np.maximum(weight, 0.001)
    return ordered(z, weight > 0.25, mask, c.scale, span, **options)


def associate(
    prior,
    observed,
    c,
    span,
    *,
    reach=0.15,
    orientation=0.061,
    limit=0.085,
    separation=0.42,
    report=None,
):
    """One range-aware, two-way pairing of each rendered contour.

    The centre of a mixed sample can be between layers. Search both the
    silhouette and the front side of each strong step. The reverse search
    offers unmatched silhouette evidence, never a second edge for a step.
    """
    rim, breaks = observed
    if not len(prior.xy) or not len(rim.xy):
        return None
    if min(span, reach, limit, orientation, separation) <= 0:
        raise ValueError("Invalid correspondence scale")
    size = c.scale * span
    source = Contour(*(np.concatenate(parts) for parts in zip(*observed)))

    def coords(edge):
        return np.column_stack(
            [
                edge.xy / (reach * size),
                edge.direction * (orientation / reach),
                np.nan_to_num(edge.near) / (span * separation),
            ]
        )

    a, b = coords(prior), coords(source)
    usable = np.flatnonzero(np.isfinite(source.near))
    if not len(usable):
        return None
    forward = usable[cKDTree(b[usable]).query(a)[1]]
    back = cKDTree(a).query(b[: len(rim.xy)])[1]
    i = np.r_[np.arange(len(forward)), back]
    j = np.r_[forward, np.arange(len(back))]
    u, w = prior.direction[i], source.direction[j]
    cosine = scalar(u, w)
    error = source.xy[j] - prior.xy[i]
    distance = scalar(error, error)
    measure = 0.5 * np.r_[prior.area, rim.area] * ramp(0.25, 0.91, cosine)
    dz = np.abs(prior.near[i] - source.near[j]) / span
    compatible = 1.0 / (1.0 + (np.nan_to_num(dz, nan=100.0) / separation) ** 4)
    measure *= np.exp(-0.5 * distance / (reach * size) ** 2) * compatible
    if report is not None:
        report.update(
            render=int(len(prior.xy)),
            outer=int(len(rim.xy)),
            inner=int(len(breaks.xy)),
            stepAssignments=int((forward >= len(rim.xy)).sum()),
            rejectedFar=int((compatible < 0.05).sum()),
            absent=int((~np.isfinite(dz)).sum()),
        )
    n = unit(u + w)
    p = c.unproject(np.column_stack([prior.xy[i], prior.near[i]]))
    q = c.unproject(np.column_stack([source.xy[j], prior.near[i]]))
    axis = n[:, 0, None] * c.R[0] - n[:, 1, None] * c.R[1]
    ray = unit(
        c.unproject(np.column_stack([source.xy[j], prior.near[i] + span * 0.025])) - q
    )
    normal = unit(axis - ray * scalar(ray, axis)[:, None])
    gap = scalar(q - p, normal)
    return p, normal, limit * span * np.tanh(gap / (span * limit)), measure


def distinguish(
    v,
    guide,
    c,
    observed,
    span,
    amount,
    weight,
    *,
    reach=0.15,
    separation=0.42,
    orientation=0.061,
):
    """Adapt only the outward vote to the currently visible depth layer."""
    select = np.flatnonzero(weight > 1.0e-6)
    if not len(select):
        return amount, weight
    rim, breaks = observed
    source = Contour(*(np.concatenate(parts) for parts in zip(*observed)))
    valid = np.flatnonzero(np.isfinite(source.near))
    if not len(valid):
        return amount, weight
    size = c.scale * span

    def terms(xy, d, z):
        return np.column_stack(
            (xy / (reach * size), d * (orientation / reach), z / (span * separation))
        )

    q = c.project(v[select])
    g = unit((guide[select] @ c.R[:2].T) * [1, -1])
    tree = cKDTree(terms(source.xy[valid], source.direction[valid], source.near[valid]))
    j = valid[tree.query(terms(q[:, :2], g, q[:, 2]))[1]]
    dz = np.abs(q[:, 2] - source.near[j]) / span
    confidence = 1.0 / (1.0 + (dz / separation) ** 4)
    reuse = j >= len(rim.xy)
    direction = source.direction[j]
    vote = np.sum((source.xy[j] - q[:, :2]) * direction, axis=1)
    vote *= (
        1.0 - getattr(c, "inverse_distance", 0.0) * (q[:, 2] - c.offset[2])
    ) / c.scale
    amount[select[reuse]] = vote[reuse]
    weight[select] *= confidence * np.where(
        reuse, ramp(0.25, 0.91, scalar(g, direction)), 1.0
    )
    return amount, weight
