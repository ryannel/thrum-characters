"""Admissible motion of a visible occlusion or silhouette.

Apply a bound to a proposed step, never a new force. Pixels that already
agree allow subpixel motion. A displaced edge also allows travel toward its
measured position. A point seen by multiple cameras must meet *all* these
limits. Re-render afterward because first hits can change.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from raster import sample, interp
from depth.section import raster_camera
from depth.shell.outline import constraints
from depth.shell.screen import differential
from rim_transport import records, diffuse
from depth.shell.surface import average
from depth.shell.fairing import smooth, iterations
from edge_limits import sections, read_order
from rim_transport import curves, hits


def fraction(motion, gap, slack, ratio=1.0):
    """Maximal step on a perspective ray with positive denominator.

    The pixel displacement at time t is end * t*r / (1 + t*(r-1)),
    where r is the ratio of final to initial homogeneous denominators.
    """
    if slack < 0 or np.any(np.asarray(ratio) <= 0):
        raise ValueError("Invalid sampling slack or perspective")
    allowance = slack + np.maximum(0.0, np.sign(motion) * gap)
    excess = np.maximum(0.0, np.abs(motion) - allowance)
    total = allowance + ratio * excess
    return np.divide(
        allowance, total, out=np.ones_like(total, dtype=float), where=excess > 0
    )


def metric(v, t):
    """Intrinsic lengths on unique, undirected edges."""
    # Store every edge only once. Duplicate interior edges would double
    # their length in a COO-to-CSR conversion.
    a = t.ravel()
    b = np.roll(t, -1, axis=1).ravel()
    adj = sparse.csr_matrix((np.ones(len(a), "B"), (a, b)), (len(v), len(v)))
    i, j = sparse.triu(adj.maximum(adj.T), 1).nonzero()
    length = np.linalg.norm(v[i] - v[j], axis=1)
    return sparse.csr_matrix((length, (i, j)), shape=adj.shape)


def spread(v, t, limit, width, blur):
    """Propagate a bound by shortest paths along triangles, never through air."""
    if width <= 0 or not 0 <= blur < width:
        raise ValueError("Require positive support and a smaller blur")
    ids = np.flatnonzero(limit < 1.0)
    if not len(ids):
        return np.ones(len(v))
    edges = metric(v, t).tocoo()
    i, j, length = edges.row, edges.col, edges.data
    n = len(v)
    # A virtual source gives every seed its own initial cost.
    graph = sparse.csr_matrix(
        (
            np.r_[length / width, limit[ids]],
            (np.r_[i, np.full(len(ids), n)], np.r_[j, ids]),
        ),
        shape=(n + 1, n + 1),
    )
    distances = dijkstra(graph, directed=False, indices=n, limit=1.0)[:n]
    values = np.minimum(limit, distances)
    if blur:
        k = iterations(v, t, blur)
        values = np.minimum(values, smooth(average(t, n), values.astype("f"), k))
    return np.clip(values, 0.0, 1.0)


def restrict(
    limit,
    v,
    t,
    dx,
    e,
    span,
    *,
    pitch,
    minimum,
    band,
    reach,
    layer,
    slack,
    interior,
    mass=None,
):
    c, mask, sdf, z, _, valid, _ = constraints(e, pitch * span)
    h, w = mask.shape
    pos = c.project(v)
    face, bary, d = raster_camera(c, np.float32(pos), t, w, h, exterior_only=True)
    visible = face >= 0
    edge, rim = curves(d, visible, c, span, minimum=minimum, band=band)
    ii = np.nonzero(rim)[0]
    # Signed positive inside. The interface between adjacent pixels lies
    # half a pixel before the centre of the first background pixel.
    field = sdf - 0.5 * np.sign(sdf)
    gap = sample(np.float32(field), edge.xy[ii]) if len(ii) else np.empty(0)
    n = len(ii)
    if interior and (~rim).any():
        depth, good = read_order(e, mask.shape, z, valid)
        jj, amount = sections(
            edge,
            rim,
            c.scale,
            span,
            (visible, d, None),
            (mask, depth, good),
            reach=reach,
            layer=layer,
        )
        keep = ~rim[jj]
        ii = np.r_[ii, jj[keep]]
        gap = np.r_[gap, amount[keep]]
    if not len(ii):
        return dict(rim=0, interior=0, clipped=0)
    y, x = hits(edge, ii, face, d)
    tri = t[face[y, x]]
    delta = c.project(v[tri].reshape(-1, 3) + dx[tri].reshape(-1, 3)).reshape(-1, 3, 3)
    p = pos[tri]
    motion = np.einsum("ijk,ik->ij", delta[:, :, :2] - p[:, :, :2], edge.direction[ii])
    k = getattr(c, "inverse_distance", 0.0)
    ratio = (1 - k * (delta[:, :, 2] - c.offset[2])) / (
        1 - k * (p[:, :, 2] - c.offset[2])
    )
    permitted = fraction(motion, gap[:, None], slack, ratio)
    # Linearised silhouette normals overconstrain a translating corner.
    # A proposal whose transported *pair* straddles the measured edge
    # already agrees there. Test both sides, in their original order.
    origin = np.column_stack((x, y))
    q = np.column_stack((x, y, d[y, x]))
    shift = interp(dx, t, face[y, x], bary[y, x])
    moved = c.project(c.unproject(q) + shift)
    first = np.floor(moved[:, :2] + 0.5).astype("i")
    second = first + np.rint(2.0 * (edge.xy[ii] - origin)).astype("i")

    def lookup(at):
        xx, yy = at.T
        ok = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        uv = np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)
        fg = mask[uv].copy()
        if len(ii) > n:
            at_inner = tuple(a[n:] for a in uv)
            ok[n:] &= ~fg[n:] | good[at_inner]
            fg[n:] &= depth[at_inner] >= moved[n:, 2] - 0.5 * edge.jump[ii[n:]]
        return ok, fg

    inside, yes = lookup(first)
    outside, no = lookup(second)
    permitted[inside & outside & yes & ~no] = 1.0
    np.minimum.at(limit, tri.ravel(), permitted.ravel())
    if mass is not None:
        # Project only the forbidden component. An orthographic contour
        # can never restrict depth along its own ray. Retain the compatible
        # constraints too, so another contour cannot move them freely.
        u, v_axis, _ = differential(c, q)
        axes = edge.direction[ii, :1] * u + edge.direction[ii, 1:] * v_axis
        axes /= np.maximum(1.0e-10, np.linalg.norm(axes, axis=1, keepdims=True))
        bar = bary[y, x]
        weights = np.column_stack((1.0 - bar.sum(1), bar))
        for k in range(3):
            offset = np.sum(axes * dx[tri[:, k]], axis=1) * (permitted[:, k] - 1.0)
            vote = records(axes, offset, weights[:, k].clip(0, 1) * edge.area[ii])
            np.add.at(mass, tri[:, k], vote)
    clipped = (permitted < 1).any(axis=1)
    return dict(
        rim=n,
        interior=len(ii) - n,
        clipped=int(clipped.sum()),
        clippedRim=int(clipped[:n].sum()),
    )


def protect(
    v,
    t,
    dx,
    images,
    span,
    *,
    pitch=0.005,
    width=0.21,
    blur=0.026,
    minimum=0.077,
    band=0.024,
    reach=0.20,
    layer=0.32,
    slack=0.5,
    interior=True,
    normal_only=False,
    prior=0.08,
):
    if (
        span <= 0
        or min(pitch, minimum, band, reach, layer) <= 0
        or slack < 0
        or dx.shape != v.shape
        or not np.isfinite(dx).all()
    ):
        raise ValueError("Invalid projected bound or displacement")
    limit = np.ones(len(v))
    mass = np.zeros((len(v), 9), "f") if normal_only else None
    results = {}
    for e in images:
        results[e.name] = restrict(
            limit,
            v,
            t,
            dx,
            e,
            span,
            pitch=pitch,
            minimum=minimum,
            band=band,
            reach=reach,
            layer=layer,
            slack=slack,
            interior=interior,
            mass=mass,
        )
    if normal_only:
        correction = diffuse(v, t, mass, width * span, prior=prior)
        return dx + correction, dict(
            views=results,
            bounded=int(np.sum(limit < 1.0)),
            correction=np.percentile(
                np.linalg.norm(correction, axis=1), [50, 95, 100]
            ).tolist(),
        )
    step = spread(v, t, limit, width * span, blur * span)
    return dx * step[:, None], dict(
        views=results,
        bounded=int(np.sum(limit < 1.0)),
        retained=np.percentile(step, [5, 50, 95]).tolist(),
    )
