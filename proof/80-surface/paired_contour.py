"""Only redirect a silhouette constraint where two surfaces compete.

Observe an inward, nearer contour behind the measured rim in the image.
Test whether the rendered near contour belongs there. Everywhere else
retain the original unsigned-range-independent silhouette displacement.
"""

import numpy as np
from scipy.spatial import cKDTree
from base import unit, ramp
from depth.shell.normal_fit import scalar
from depth.shell.occluding import links, match_outline, Contour
from contour_layers import reduce


def hidden(observed, size, reach, orientation):
    """Where the outer rim reveals the *far* side of a nearby depth step."""
    rim, inner = observed
    if not len(inner.xy):
        return np.zeros(len(rim.xy), bool)
    ids, dist, align = links(rim, inner, size * orientation)
    # A weaker distant edge cannot compete with a clean silhouette.
    inside = scalar(rim.xy - inner.xy[ids], rim.direction)
    mid = inner.near[ids] - 0.5 * inner.jump[ids]
    return (
        (dist <= 2 * reach * size) & (align > 0.25) & (inside >= 0) & (rim.near < mid)
    )


def proposal(observed, x, g, z, index, scale, span, reach, orientation, separation):
    """Select the closer of the two layers in position, tangent and depth."""
    rim, inner = observed
    size = span * scale
    mask = hidden(observed, size, reach, orientation)
    # Only switch layers if the model point is closer than the measured
    # external rim. Unknown range is neutral, never synthetic background.
    i = np.flatnonzero(mask[index] & (z > rim.near[index]))

    def cost(x, g, z):
        return np.column_stack(
            (x / (size * reach), g * (orientation / reach), z / (span * separation))
        )

    if not len(i):
        return i, i
    near = cost(inner.xy, inner.direction, inner.near)
    query = cost(x[i], g[i], z[i])
    j = index[i]
    outer = cost(rim.xy[j], rim.direction[j], rim.near[j])
    score, k = cKDTree(near).query(query)
    ok = (
        (score < np.linalg.norm(query - outer, axis=1))
        & (z[i] > inner.near[k] - 0.5 * inner.jump[k])
        & (scalar(g[i], inner.direction[k]) > 0.25)
    )
    return i[ok], k[ok]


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
    rim, inner = observed
    line = match_outline(
        prior, rim, c, span, reach=reach, orientation=orientation, limit=limit
    )
    if line is None or not len(inner.xy):
        return line
    p, n, d, w = line
    forward, _, _ = links(prior, rim, c.scale * span * orientation)
    i, j = proposal(
        observed,
        prior.xy,
        prior.direction,
        prior.near,
        forward,
        c.scale,
        span,
        reach,
        orientation,
        separation,
    )
    if report is not None:
        report.update(stepAssignments=len(i))
    if not len(i):
        return line
    # The reciprocal pull from a far rim on the nearer layer must stop
    # too. An actually rendered far contour remains authoritative.
    reverse, _, _ = links(rim, prior, c.scale * span * orientation)
    mask = np.zeros(len(prior.xy), bool)
    mask[i] = True
    hide = hidden(observed, c.scale * span, reach, orientation)
    w[len(prior.xy) :][mask[reverse] & hide] = 0.0
    a, b = prior.direction[i], inner.direction[j]
    cosine = scalar(a, b)
    delta = inner.xy[j] - prior.xy[i]
    err = scalar(delta, delta)
    importance = 0.5 * prior.area[i] * ramp(0.25, 0.91, cosine)
    importance *= np.exp(-0.5 * err / (reach * c.scale * span) ** 2)
    importance /= 1.0 + ((inner.near[j] - prior.near[i]) / (span * separation)) ** 4
    q = c.unproject(np.column_stack([inner.xy[j], prior.near[i]]))
    ray = unit(
        c.unproject(np.column_stack([inner.xy[j], prior.near[i] + 0.025 * span])) - q
    )
    axis = unit(a + b)
    plane = axis[:, 0, None] * c.R[0] - axis[:, 1, None] * c.R[1]
    normal = unit(plane - ray * scalar(ray, plane)[:, None])
    gap = scalar(q - p[i], normal)
    n[i] = normal
    d[i] = limit * span * np.tanh(gap / (limit * span))
    w[i] = importance
    return p, n, d, w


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
    rim, inner = observed
    if not len(inner.xy) or not len(rim.xy):
        return amount, weight
    sel = np.flatnonzero(weight > 1.0e-6)
    if not len(sel):
        return amount, weight
    q = c.project(v[sel])
    g = unit((guide[sel] @ c.R[:2].T) * [1.0, -1.0])
    sample = Contour(q[:, :2], g, q[:, 2], weight[sel], weight[sel])
    index, _, _ = links(sample, rim, c.scale * span * orientation)
    i, j = proposal(
        observed,
        sample.xy,
        g,
        sample.near,
        index,
        c.scale,
        span,
        reach,
        orientation,
        separation,
    )
    if not len(i):
        return amount, weight
    direction = inner.direction[j]
    vote = scalar(inner.xy[j] - q[i, :2], direction)
    vote *= (
        1.0 - getattr(c, "inverse_distance", 0.0) * (q[i, 2] - c.offset[2])
    ) / c.scale
    k = sel[i]
    amount[k] = vote
    weight[k] *= ramp(0.25, 0.91, scalar(g[i], direction)) / (
        1.0 + ((q[i, 2] - inner.near[j]) / (span * separation)) ** 4
    )
    return amount, weight
