"""Crop an exported triangulation at a plane, sharing new edge vertices."""

import numpy as np


def crop(vertices, triangles, axis, minimum):
    v = np.asarray(vertices)
    t = np.asarray(triangles)
    if (
        not np.isfinite(v).all()
        or t.ndim != 2
        or t.shape[1] != 3
        or t.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid input triangulation")
    signed = v[:, axis] - minimum
    return _clip(v, t, axis, minimum, signed)


def _clip(v, t, axis, minimum, signed):
    count = (signed >= 0)[t].sum(1)
    keep = t[count == 3]
    indices = {}
    extra = []
    pieces = []

    def intersect(i, j):
        if i > j:
            i, j = j, i
        if signed[i] == 0:
            return i
        if signed[j] == 0:
            return j
        if (i, j) not in indices:
            ratio = float(signed[i]) / (signed[i] - signed[j])
            p = v[i] + ratio * (v[j] - v[i])
            p[axis] = minimum
            indices[i, j] = len(v) + len(extra)
            extra.append(p)
        return indices[i, j]

    for tri in t[(count > 0) & (count < 3)]:
        poly = []
        for i, j in zip(tri, np.roll(tri, -1)):
            if signed[i] >= 0:
                poly.append(i)
            if (signed[i] >= 0) != (signed[j] >= 0):
                poly.append(intersect(i, j))
        poly = list(dict.fromkeys(poly))
        for k in range(1, len(poly) - 1):
            pieces.append([poly[0], poly[k], poly[k + 1]])
    if pieces:
        keep = np.vstack((keep, np.asarray(pieces, dtype=t.dtype)))
    if not len(keep):
        raise ValueError("No visible geometry after crop")
    ids, remap = np.unique(keep, return_inverse=True)
    full = np.vstack((v, np.array(extra))) if extra else v
    return full[ids], remap.reshape(-1, 3).astype("i")


def attachment_crop(vertices, triangles, axis, minimum):
    """Cut only the material below the plane connected to the open end.

    A projecting part of a connected object can hang below the same plane.
    Cutting it too would open a new hole. Keep every such triangle exactly.
    Require one original opening and one resulting opening. Do not repair
    pre-existing holes or choose an opening by area or by vertex order.
    """
    from scipy.sparse.csgraph import connected_components
    from .boundary import loop
    from .surface import graph

    v = np.asarray(vertices)
    t = np.asarray(triangles)
    original = loop(t, len(v))
    signed = v[:, axis] - minimum
    if not (signed[original] < 0).all():
        raise ValueError("Cut crosses the original boundary")
    below = np.flatnonzero(signed < 0)
    g = graph(t, len(v))[below][:, below]
    count, group = connected_components(g, directed=False)
    touched = np.unique(group[np.searchsorted(below, original)])
    if len(touched) != 1:
        raise ValueError("Disconnected attachment")
    preserve = below[group != touched[0]]
    # Each edge incident to a preserved vertex has no negative neighbour
    # in the removed component. Its exact height is therefore immaterial
    # to the sign test and to every interpolation along a cut edge.
    signed[preserve] = 0.0
    body, faces = _clip(v, t, axis, minimum, signed)
    ring = loop(faces, len(body))
    if not np.all(body[ring, axis] == minimum):
        raise ValueError("Incomplete cross section")
    info = dict(components=int(count), retained=int(len(preserve)))
    return body, faces, ring, info
