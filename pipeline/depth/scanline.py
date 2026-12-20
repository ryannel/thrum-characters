"""Lateral range equations at a subpixel occlusion, in any model units.

A large change in depth between adjacent pixels can be a steep but
continuous surface. Walk the projected mesh from the near sample. If it
turns away or ends before reaching the next sample, the last forward
edge gives both the current subpixel position and its derivative.
The reference stays fixed. All measurements retain their depth terms.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from .occlusion import transitions


def adjacency(faces):
    """Neighbour opposite each vertex. -1 is open and -2 is non-manifold."""
    t = np.asarray(faces)
    if t.ndim != 2 or t.shape[1] != 3 or not t.size or t.dtype.kind not in 'iu' or t.min() < 0:
        raise ValueError('Expected indexed triangles')
    pairs = np.sort(t[:, [[1, 2], [2, 0], [0, 1]]], axis=2).reshape(-1, 2)
    if np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError('Repeated triangle vertex')
    # Sorting by both indices avoids overflow for large source indices.
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    keys = pairs[order]
    cuts = np.r_[0, np.flatnonzero((keys[1:] != keys[:-1]).any(axis=1)) + 1, len(order)]
    numbers = np.diff(cuts)
    starts = cuts[:-1][numbers == 2]
    first, second = order[starts], order[starts + 1]
    result = np.full(len(order), -1, dtype=int)
    result[first], result[second] = second // 3, first // 3
    if np.any(numbers > 2):
        result[order[np.repeat(numbers > 2, numbers)]] = -2
    return result.reshape(t.shape)


@dataclass(frozen=True)
class Exit:
    """One edge linearly interpolated in the direction of each valid scan."""
    index: np.ndarray
    alpha: np.ndarray
    edge: np.ndarray
    bary: np.ndarray
    normal: np.ndarray
    cosine: np.ndarray
    status: np.ndarray

    def distance(self, shifts):
        """One unit is one pixel. Stop at the last centre changing sides."""
        delta = np.asarray(shifts)[self.index]
        if np.any(delta == 0):
            raise ValueError('Expected a nonzero change of visibility')
        return delta + (delta < 0) - self.alpha


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def locate(projected, faces, neighbors, p, q, first, last):
    """Follow straight adjacent pixel segments across a triangle mesh.

    Scan coordinates are (x,y) in the projected image. First and last
    are the actual first-hit triangle IDs at p and q. Movement across
    a vertex, an edge in the scan line or an unresolved visibility tie
    is deliberately left to the ordinary range equations.
    """
    t = np.asarray(faces)
    p, q = np.asarray(p, float), np.asarray(q, float)
    first, last = np.asarray(first), np.asarray(last)
    if (p.ndim != 2 or p.shape != (len(p), 2) or q.shape != p.shape or
            neighbors.shape != t.shape or first.shape != last.shape or first.shape != (len(p),)
            or first.dtype.kind not in 'iu' or last.dtype.kind not in 'iu'
            or np.any((first < 0) | (first >= len(t)) | (last < 0) | (last >= len(t)))
            or not np.isfinite(p + q).all() or not np.allclose(np.linalg.norm(q-p, axis=1), 1.)):
        raise ValueError('Expected one-pixel segments with occupied endpoints')
    # Use the same coordinates as the compiled rasteriser.
    xy = np.asarray(projected, np.float32)[:, :2].astype(float)
    alpha = np.zeros(len(first))
    edge = np.zeros((len(first), 2), dtype=int)
    status = np.full(len(first), 'ambiguous', dtype='<U10')
    face = first.astype(np.int64)
    active = np.arange(len(first))
    eps = 128. * np.finfo(float).eps
    # The segment intersects a projected triangle in one interval at most.
    for _ in range(len(t)):
        if not len(active):
            break
        f = face[active]
        corners = xy[t[f]]
        area = _cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
        a = corners[:, [1, 2, 0]]
        d = corners[:, [2, 0, 1]] - a
        sign = np.sign(area)[:, None]
        start = _cross(d, p[active, None] - a) * sign
        slope = _cross(d, (q-p)[active, None]) * sign
        at = start + alpha[active, None]*slope
        scale = np.maximum(1., (np.abs(start) + np.abs(slope)).max(axis=1))
        tol = eps*scale
        good = (abs(area) > tol) & (at >= -tol[:, None]).all(axis=1)
        good &= ~((abs(at) <= tol[:, None]) & (slope == 0.)).any(axis=1)
        turn = good & ((abs(at) <= tol[:, None]) & (slope < 0.)).any(axis=1)
        status[active[turn & (alpha[active] > 0)]] = 'fold'
        limit = np.divide(-start, slope, out=np.full_like(start, np.inf), where=slope < 0.)
        j = limit.argmin(axis=1)
        end = limit[np.arange(len(active)), j]
        reaches = good & (end >= 1. - eps)
        status[active[reaches & (f == last[active])]] = 'continuous'
        status[active[reaches & (f != last[active]) & (end > 1. + eps)]] = 'other'
        single = (limit <= end[:, None] + eps).sum(axis=1) == 1
        through = good & ~turn & ~reaches & single & (end > alpha[active] + eps)
        forward = neighbors[f, j]
        status[active[through & (forward == -1)]] = 'open'
        # Record the outgoing edge before the next triangle can fold back.
        run = active[through]
        alpha[run] = end[through]
        edge[run] = t[f[through, None], (j[through, None] + [1, 2]) % 3]
        keep = through & (forward >= 0)
        active = active[keep]
        face[active] = forward[keep]

    i = np.flatnonzero((status == 'fold') | (status == 'open'))
    u, v = xy[edge[i]].transpose(1, 0, 2)
    direction = (q-p)[i]
    point = p[i] + alpha[i, None]*direction
    length = np.linalg.norm(v-u, axis=1)
    along = np.sum((point-u)*(v-u), axis=1)/length**2
    normal = (v-u)[:, [1, 0]] * [1., -1.] / length[:, None]
    cosine = np.sum(normal*direction, axis=1)
    normal *= np.sign(cosine)[:, None]
    valid = (along > 0.) & (along < 1.) & (cosine != 0.)
    status[i[~valid]] = 'ambiguous'
    idx = i[valid]
    return Exit(idx, alpha[idx], edge[idx], np.c_[1.-along, along][valid],
                normal[valid], abs(cosine[valid]), status)


def constraints(v, t, view, maps, width, mass, buffer=None, occluder=None, *,
                neighbors=None, diagnostics=None):
    """Additional rows for fusion.increment using the actual moving edge.

    width is the physical search radius. mass converts a line sum to
    surface energy. Callers with many views can share one adjacency table.
    """
    if not np.isfinite([width, mass]).all() or width <= 0 or mass < 0:
        raise ValueError('Expected a positive search width and nonnegative line weight')
    cam = view.camera
    projected = cam.project(v)
    hit, _, depth = view.render(v, t) if buffer is None else buffer
    if occluder is not None:
        other, _, z = view.render(*occluder)
        hit = np.where((other >= 0) & (z > depth), -1, hit)
    for y, x, axis, sign, delta, gain in transitions(view, hit, depth, width):
        if neighbors is None:
            neighbors = adjacency(t)
        p = np.column_stack([x, y])
        q = p + np.eye(2, dtype=int)[axis]*sign[:, None]
        result = locate(projected, t, neighbors, p, q, hit[y, x], hit[q[:, 1], q[:, 0]])
        i = result.index
        if diagnostics is not None:
            diagnostics(view, axis, p, q, delta, result)
        if not len(i):
            continue
        gradient = (result.normal * [1., -1.]) @ cam.R[:2]
        target = result.cosine * result.distance(delta) / cam.scale
        strength = gain[i]*result.cosine*mass*view.weight/cam.scale
        if view.confidence is not None:
            strength *= view.confidence[y[i], x[i]]
        B = sparse.csr_matrix((result.bary.ravel(), (np.arange(len(i)).repeat(2), result.edge.ravel())),
                              shape=(len(i), len(v)))
        row = sum((B @ m).multiply(a[:, None]) for m, a in zip(maps, gradient.T, strict=True))
        yield row, target, strength
