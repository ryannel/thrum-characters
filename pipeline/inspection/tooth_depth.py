"""Identify the individual crowns behind occluders.

A hidden tooth on a projection ray does not necessarily support a local
edit to the object in front. Keep the depth interval and both material IDs.
Names are template addresses, not labels for the unseen subject's teeth.
"""

import numpy as np
from dataclasses import dataclass
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from raster import raster
from inspection.layers import partition


def order(v, t, each=7):
    """Sign from skull x, rank by distance from the central incisors.

    The canonical rig is upright, looking down +z with two complete sides.
    Refuse missing, fused or split components. Never silently rerank an arch
    missing an anatomical station.
    """
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or not np.isfinite(v).all()
        or t.ndim != 2
        or t.shape[1] != 3
        or t.dtype.kind not in "iu"
        or not len(t)
        or t.min() < 0
        or t.max() >= len(v)
        or not 1 <= each <= 16
    ):
        raise ValueError("Check neutral geometry")
    unique, tr = np.unique(t, return_inverse=True)
    tr = tr.reshape(t.shape)
    graph = csr_matrix(
        (np.ones(t.size), (tr.ravel(), np.roll(tr, 1, 1).ravel())),
        shape=(len(unique),) * 2,
    )
    n, index = connected_components(graph, directed=False)
    if n != 2 * each:
        raise ValueError("Check independent crowns")
    p = v[unique]
    centers = np.vstack([p[index == i].mean(0) for i in range(n)])
    mid = float((centers[:, 0].min() + centers[:, 0].max()) * 0.5)
    arc = np.hypot(centers[:, 0] - mid, centers[:, 2] - centers[:, 2].max())
    rank = np.zeros(n, int)
    for side in (-1, 1):
        ids = np.flatnonzero(side * (centers[:, 0] - mid) > 0.0)
        if len(ids) != each:
            raise ValueError("Check arch sides")
        rank[ids[np.argsort(arc[ids])]] = side * np.arange(1, each + 1)
    return rank[index[tr[:, 0]]], mid


def label(k):
    if not k:
        raise ValueError("No crown")
    return ("R" if k < 0 else "L") + str(abs(int(k)))


@dataclass
class Layers:
    crown: np.ndarray
    distance: np.ndarray
    rays: object
    near_gum: np.ndarray
    deep_gum: np.ndarray
    crossed: np.ndarray
    stats: dict


def measure(
    estimate,
    visible,
    part,
    depth,
    first_x,
    crown,
    behind,
    step,
    uncertainty,
    *,
    limit=5.0
):
    """Positive depth is toward the camera. first_x is neutral material x
    relative to the midline of the arch, independent of the current pose.
    """
    if (
        not 0 < limit < 100
        or not all(
            a.shape == visible.shape for a in (part, depth, first_x, crown, behind)
        )
        or not np.isfinite(depth + first_x + behind).all()
        or crown.dtype.kind != "i"
    ):
        raise ValueError("Check projected layers")
    found = crown != 0
    rays = partition(estimate, visible, found, part, step, uncertainty)
    gap = np.where(found, depth - behind, 0.0)
    if np.min(gap) < -0.03 or np.max(abs(gap[visible]), initial=0.0) > 0.03:
        raise ValueError("Inconsistent occlusion depths")
    gum = rays.blocked & (part == 8)
    near = gum & (gap <= limit)
    deep = gum & ~near
    crossed = gum & (np.abs(first_x) > 1.0) & (first_x * np.sign(crown) < 0)

    def area(x):
        return round(float(np.count_nonzero(x) * step**2), 4)

    detail = {}
    for i in np.unique(crown[found]):
        x = crown == i
        detail[label(i)] = dict(
            visible=area(x & visible),
            matched=area(x & rays.visible),
            gum=area(x & gum),
            deep=area(x & deep),
            opposite=area(x & crossed),
            excess=area(x & rays.excess),
        )
    hit_stats = {}
    for k in np.unique(part[rays.blocked]):
        x = rays.blocked & (part == k)
        hit_stats[str(k)] = dict(
            p10_50_90_mm=np.percentile(gap[x], [10, 50, 90]).round(3).tolist(),
            past_mm2={str(cut): area(x & (gap > cut)) for cut in (2, 5, 10, 20)},
        )
    profile = dict(
        local_gum=area(near),
        remote_gum=area(deep),
        opposite_gum=area(crossed),
        lost=area(rays.displaced | rays.blocked),
        skin=area(rays.blocked & (part == 1)),
        tongue=area(rays.blocked & (part == 7)),
        other_arch=area(rays.blocked & np.isin(part, [5, 6])),
    )
    return Layers(
        crown,
        gap,
        rays,
        near,
        deep,
        crossed,
        dict(
            profile=profile,
            by_tooth=detail,
            by_blocker=hit_stats,
            limit_mm=limit,
            **rays.stats
        ),
    )


def render(shot, pose, screen, tag, target):
    if tag not in (5, 6):
        raise ValueError("Check arch")
    t = pose.tri[pose.part == tag]
    ids, mid = order(pose.neutral, t)
    first_x = screen.sample(pose.neutral[:, :1], pose.tri)[:, :, 0] - mid
    hit, _, depth = raster(
        shot.plane.clip(shot.camera.project(pose.action)), t, *shot.plane.size
    )
    crown = np.where(hit >= 0, ids[hit], 0)
    return measure(
        target,
        screen.part == tag,
        screen.part,
        screen.depth,
        first_x,
        crown,
        depth,
        shot.plane.step,
        max(0.3, shot.residual),
    )
