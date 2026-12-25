"""Replace three MHR triangle curtains with editable lip and lid openings."""

from functools import lru_cache

import numpy as np
from mhr_lining import ocular, oral
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from mhr_assets import source, convert
from mhr_fit import ORIGIN


def rings(f):
    paired = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, i, count = np.unique(np.sort(paired, axis=1), axis=0, return_counts=True, return_index=True)
    b = paired[i[count == 1]]
    assert len(set(b[:, 0])) == len(b) and max(count) <= 2
    following = dict(b.tolist())
    out = []
    while following:
        first = next(iter(following))
        seq = [first]
        while (j := following.pop(seq[-1])) != first:
            seq.append(j)
        out.append(np.asarray(seq))
    return sorted(out, key=len, reverse=True)


@lru_cache(maxsize=2)
def isolate(lod):
    s = source(lod)
    v = convert(s["base_shape"]) - ORIGIN
    t = s["faces"]
    w = (s["skin_weights"] * (s["skin_indices"] == 114)).sum(axis=1)
    c = v[t].mean(axis=1)
    dz = np.ptp(v[t, 2], axis=1)
    # Detect curtains from the sharp step in jaw skinning or blink travel,
    # never from a fitted identity's appearance.
    blink = 10 * s["shape_vectors"][57:59, :, 1].sum(axis=0)
    lid = np.ptp(blink[t], axis=1)
    mouth = (
        (abs(c[:, 0]) < 27)
        & (c[:, 2] < -48)
        & (c[:, 2] > -80)
        & (c[:, 1] < -11)
        & (np.ptp(w[t], axis=1) > (0.08 if lod == 0 else 0.12))
    )
    eyes = (
        (abs(c[:, 0]) > 13)
        & (abs(c[:, 0]) < 53)
        & (abs(c[:, 2] - 2) < 10)
        & (c[:, 1] < 0)
        & (dz > 1.3)
        & (lid > 1.8)
    )
    keep = (v[t, 2].min(1) > -168) & ~mouth & ~eyes
    ids, tri = np.unique(t[keep], return_inverse=True)
    tri = tri.reshape(-1, 3)
    neck, lip, eye0, eye1 = rings(tri)
    assert (len(lip), len(eye0), len(eye1)) == ((96, 57, 57) if lod == 0 else (48, 29, 29))
    eyesides = {("EyeLeft" if v[ids[q], 0].mean() > 0 else "EyeRight"): q[::-1] for q in (eye0, eye1)}
    uv = s["texcoords"][s["texcoord_faces"][keep]]
    return ids, tri, w[ids].astype(float), uv, np.flatnonzero(keep), neck[::-1], lip[::-1], eyesides


def path_distance(v, t, seeds):
    a = t.ravel()
    b = np.roll(t, 1, axis=1).ravel()
    length = np.linalg.norm(v[a] - v[b], axis=1)
    A = coo_matrix((length, (a, b)), shape=(len(v), len(v))).tocsr()
    return dijkstra(A, directed=False, indices=seeds, min_only=True)


def seam(v, t, weights, uv, native, edge, rows, weights_in, slot):
    """Stitch a hidden lining to an existing edge with its own UV island."""
    count = len(edge)
    n_rows = len(rows)
    current = np.concatenate(
        [edge[None, :], np.arange(len(v), len(v) + count * n_rows).reshape(n_rows, count)]
    )
    centre = len(v) + n_rows * count
    a = current[:-1].ravel()
    b = np.roll(current[:-1], -1, axis=1).ravel()
    c = np.roll(current[1:], -1, axis=1).ravel()
    d = current[1:].ravel()
    cap = current[-1]
    wall = np.concatenate(
        [
            np.stack((a, b, c), 1),
            np.stack((a, c, d), 1),
            np.stack((cap, np.roll(cap, -1), np.full(count, centre)), 1),
        ]
    )
    u = np.arange(count + 1) / count
    v0 = np.arange(n_rows + 2) / (n_rows + 1)
    coords = np.stack(np.meshgrid(u, v0), axis=-1)
    rows_uv = coords[:-1, :-1].reshape(-1, 2)
    q = np.stack(
        (
            rows_uv,
            coords[:-1, 1:].reshape(-1, 2),
            coords[1:, 1:].reshape(-1, 2),
            coords[1:, :-1].reshape(-1, 2),
        ),
        axis=1,
    )
    added_uv = np.concatenate([q[:-count, [0, 1, 2]], q[:-count, [0, 2, 3]], q[-count:, [0, 1, 2]]])
    if slot < 2:
        # Triangulate towards each canthus so the rim triangle uses the
        # lining sample from its own lid, not the shared corner return.
        tips = np.array([v[edge, 0].argmin(), v[edge, 0].argmax()])
        swap = (tips - 1) % count
        u = swap + n_rows * count
        wall[swap, 2] = d[swap]
        wall[u, 0] = b[swap]
        added_uv[swap, 2] = q[swap, 3]
        added_uv[u, 0] = q[swap, 1]
    added_uv = added_uv * [0.43, 0.21] + [0.535, 0.03 + 0.24 * slot]
    points = np.vstack([v, *rows, np.mean(rows[-1], axis=0)])
    return (
        points,
        np.vstack((t, wall)),
        np.concatenate((weights, weights_in.ravel(), [weights_in[-1].mean()])),
        np.vstack((uv, added_uv)),
        np.concatenate((native, np.full(len(wall), -1, dtype=int))),
    )


def angle(edge, neutral):
    """Monotonic arclength around the aperture. Pin both corner extrema."""
    x = neutral[edge, 0]
    start = x.argmax()
    p = neutral[np.roll(edge, -start)]
    end = p[:, 0].argmin()
    length = np.linalg.norm(np.diff(np.vstack((p, p[0])), axis=0), axis=1)
    cum = np.r_[0, np.cumsum(0.70 * length + 0.30 * length.mean())]
    a = np.where(
        np.arange(len(p)) <= end,
        np.pi * cum[:-1] / cum[end],
        np.pi + np.pi * (cum[:-1] - cum[end]) / (cum[-1] - cum[end]),
    )
    return np.roll(a, start)


def inset_ring(r):
    p = r.copy()
    for _ in range(2):
        p = 0.5 * p + 0.25 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0))
    p[:, 2] = r[:, 2].min() - 5.0
    return p


@lru_cache(maxsize=2)
def neck_cap(lod):
    """Triangulate the concave shoulder cut once on the reference outline.

    The centre of a radial fan cannot see all the re-entrant edges. Clip
    ears instead, preferring short diagonals over long thin triangles.
    """
    ids, _, _, _, _, neck, *_ = isolate(lod)
    xy = inset_ring(convert(source(lod)["base_shape"][ids[neck]]))[:, :2]

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    order = np.arange(len(xy))
    out = []
    while len(order) > 3:
        cand = np.stack([np.roll(order, 1), order, np.roll(order, -1)], axis=1)
        a, b, c = xy[cand].transpose(1, 0, 2)
        area = cross(c - a, b - a)
        ratio = area / np.sum((a - c) ** 2, axis=1)
        for i in np.argsort(-ratio):
            s = xy[order]
            inside = (
                (cross(b[i] - a[i], s - a[i]) <= 1.0e-6)
                & (cross(c[i] - b[i], s - b[i]) <= 1.0e-6)
                & (cross(a[i] - c[i], s - c[i]) <= 1.0e-6)
            )
            if area[i] > 1.0e-4 and inside.sum() == 3:
                out.append(cand[i])
                order = np.delete(order, i)
                break
        else:
            raise ValueError("Non-simple neck outline")
    out.append(order)
    # Keep one vertex in the interior to retain the seam's index layout.
    a, b, c = xy[np.array(out)].transpose(1, 0, 2)
    tri = out.pop(np.argmax(cross(c - a, b - a)))
    out.extend([[i, j, len(xy)] for i, j in zip(tri, np.roll(tri, -1))])
    return np.array(out), tri


def close(neutral, t, w, uv, native, neck, lip, eye_rings, eyes, wet):
    """Blind cups around the eyes, oral vestibule, and a removable neck cap.

    The source surface retains its exact UVs and vertex order. Extra skin
    loops are distinguished from the native face set by source ID -1.
    """
    args = (neutral, t, w, uv, native)
    binding = []
    for slot, (key, ring) in enumerate(eye_rings.items()):
        centre = eyes[key]
        a = angle(ring, neutral)
        start = neutral[ring]
        rows = ocular(start, a, centre)
        binding.append((len(args[0]), ring, a))
        args = seam(*args, ring, rows, np.zeros((len(rows), len(ring))), slot)
    a = angle(lip, neutral)
    rows, i = oral(neutral[lip], a, wet, (np.eye(3), np.zeros(3)), 0)
    weights = np.array([0.64 * w[lip] + 0.36 * i, i, i, i, i, i])
    binding.append((len(args[0]), lip, a))
    args = seam(*args, lip, rows, weights, 2)
    inset = inset_ring(neutral[neck])
    args = seam(*args, neck, [inset], np.zeros((1, len(neck))), 3)
    cap, tri = neck_cap(0 if len(lip) == 96 else 1)
    v, f, _, uv, _ = args
    v[-1] = inset[tri].mean(0)
    f[-len(neck) :] = cap + len(v) - len(neck) - 1
    pts = v[f[-len(neck) :]]
    a, b, c = pts.transpose(1, 0, 2)
    if np.any(np.cross(b - a, c - a)[:, 2] >= 0):
        raise ValueError("Reversed shoulder cap")
    uv[-len(neck) :] = (pts[:, :, :2] - inset[:, :2].min(0)) / np.ptp(inset[:, :2], axis=0) * [
        0.43,
        0.09,
    ] + [0.535, 0.875]
    assert not rings(args[1])
    return args, binding
