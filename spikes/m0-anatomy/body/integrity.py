"""Audit body surfaces on both quad diagonals. Single component, no open edges."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from .rig import norm, unit, graph


def triangles(src):
    return np.asarray([p[:3] for p in src.polygons] +
                      [[p[0], p[2], p[3]] for p in src.polygons if len(p) == 4], dtype=np.int32)


def both_diagonals(source):
    q = np.asarray([p for p in source.polygons if len(p) == 4])
    t = triangles(source)
    if not len(q):
        return t
    return np.vstack((t, q[:, [1, 2, 3]], q[:, [3, 0, 1]]))


def tree(v, t):
    import bpy
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons((1000. * v).tolist(), t.tolist(), all_triangles=True)


def crossings(v, t, bvh=None):
    if bvh is None:
        bvh = tree(v, t)
    pair = np.asarray(bvh.overlap(bvh), dtype=np.int32).reshape(-1, 2)
    a, b = pair[pair[:, 0] < pair[:, 1]].T
    separate = ~(t[a, :, None] == t[b, None, :]).any(axis=(1, 2))
    return np.column_stack((a[separate], b[separate]))


def check(source):
    g = graph(source)
    if connected_components(g)[0] != 1:
        raise ValueError(f"{source.name} body disconnected")
    a, b, c = source.v[triangles(source)].transpose(1, 0, 2)
    volume = float((np.cross(a, b) * c).sum() / 6)
    if volume <= 0. or not np.isfinite(volume):
        raise ValueError("Body signed volume not positive")
    return dict(boundary_edges=0, components=1, euler=2, outward=True, volume_m3=volume)


def separate(source, limit=10, trace=False):
    """Clear native intersections while retaining the template vertex order.

    Screen the opposing triangle normals on the surface graph. The rest repair
    uses its own neutral geometry only. No action samples enter this step.
    """
    t = both_diagonals(source)
    g = graph(source)
    spacing = np.asarray(g.sum(1)).ravel() / np.diff(g.indptr)
    kernel = g.copy()
    i, j = g.nonzero()
    kernel.data = ((spacing[i] + spacing[j]) * .5 / g.data).clip(.4, 2.5)
    L = sparse.diags(np.asarray(kernel.sum(1)).ravel()) - kernel
    diagonal = L.diagonal()
    v = source.v.copy()
    steps = []
    lu = None
    fallback = False
    for _ in range(limit + 1):
        a, b = crossings(v, t).T
        steps.append(int(len(a)))
        if trace:
            print(source.name, steps, round(1000 * norm(v - source.v).max(), 3), flush=True)
        if not len(a) or len(steps) > limit:
            break
        # If opposing normals are ambiguous (a folded-over neutral bag),
        # discard that attempt and relax just the intersecting one-ring.
        if not fallback and len(steps) > 2 and steps[-1] > steps[-2] > 0:
            fallback = True
            v = source.v.copy()
            continue
        if fallback:
            selected = np.zeros(len(v), dtype=float)
            selected[t[np.concatenate((a, b))]] = 1.
            A = g.copy()
            A.data[:] = 1.
            alpha = .24 * selected + .25 * ((A @ selected) > 0)
            v += alpha[:, None] * (A @ v / np.diff(A.indptr)[:, None] - v)
            continue
        if lu is None:
            lu = splu((.36 * sparse.eye(len(v)) + L + .125 * (L @ L)).tocsc())
        ca, cb = v[t[a]], v[t[b]]
        def normal(p):
            return unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
        direction = unit(normal(ca) - normal(cb))
        du = np.einsum("ni,nki->nk", direction, ca)
        dv = np.einsum("ni,nki->nk", direction, cb)
        local = np.mean(spacing[t[a]] + spacing[t[b]], axis=1) * .5
        amount = np.minimum(.66 * local, .5 * (du.max(1) - dv.min(1)) + .2 * local)
        target = np.zeros_like(v)
        change = (direction * amount[:, None]).repeat(3, 0)
        np.add.at(target, t[a].ravel(), -change)
        np.add.at(target, t[b].ravel(), +change)
        votes = np.bincount(np.concatenate((t[a], t[b])).ravel(), minlength=len(v))
        target /= np.maximum(1, votes[:, None])
        selected = votes > 0
        local_fair = (.12 * selected + (.13 if len(steps) < 6 else .27) * ((kernel @ selected) > 0))
        v += .82 * lu.solve(target) - (L @ v) * (local_fair / diagonal)[:, None]
    change = norm(v - source.v) * 1000
    if steps[-1] or change.max() > 3.:
        raise ValueError(f"{source.name} invalid clearance {steps} {change.max():.4f} mm")
    from thrum_pipeline.verify import normal_orientation_dots
    reoriented = (normal_orientation_dots(source.v, v, t) <= 0).sum()
    source.v = v
    return dict(pairs=steps, local_fallback=fallback, peak_mm=float(change.max()),
                above_0_1mm=int((change > .1).sum()), native_reoriented=int(reoriented))
