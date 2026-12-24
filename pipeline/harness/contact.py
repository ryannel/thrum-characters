"""Separate non-adjacent skin patches on the authored topology.

The narrow phase runs in Blender's geometry library. Exclude adjacent
triangles by shared vertex index and re-evaluate after every displacement.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from base import triangles, unit
from harness.surface import adjacency, surface_spacing, dot, oriented_area


def crossings(v, tri):
    import bpy  # noqa: F401  Standalone bpy registers mathutils on import.
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromPolygons(
        (v * 1000.0).tolist(), tri.tolist(), all_triangles=True, epsilon=0.0
    )
    pairs = np.asarray(tree.overlap(tree), dtype=int).reshape(-1, 2)
    a, b = pairs[pairs[:, 0] < pairs[:, 1]].T
    if not len(a):
        return np.empty((0, 2), dtype=int)
    near = (tri[a, :, None] == tri[b, None, :]).any(axis=(1, 2))
    return np.column_stack((a, b))[~near]


def relax(v, q, limit=15, protected=None, trace=False):
    a, b, d = adjacency(q, len(v))
    f = triangles(q)
    h = np.sqrt(surface_spacing(d, v))
    w = np.clip(
        (0.5 * (h[a] + h[b])) / np.maximum(np.linalg.norm(d @ v, axis=1), 1.0e-6),
        0.5,
        2.0,
    )
    L = d.T @ sparse.diags(w) @ d
    pin = np.full(len(v), 0.23)
    if protected is not None:
        pin += 25 * np.asarray(protected)
    M = (sparse.diags(pin) + 0.85 * L + 0.18 * L.T @ L).tocsc()
    lu = None
    cur = v.copy()
    history = []
    for step in range(limit + 1):
        pairs = crossings(cur, f)
        history.append(len(pairs))
        if trace:
            print(
                step,
                len(pairs),
                np.round(np.max(np.linalg.norm(cur - v, axis=1) * 1.0e3), 2),
                flush=True,
            )
        if not len(pairs) or step == limit:
            break
        if not lu:
            lu = splu(M)
        i, j = pairs.T
        n = unit(oriented_area(cur, f))
        # Estimate penetration using the incident triangle's supporting plane.
        delta = cur[f[j]] - cur[f[i]].mean(1, keepdims=True)
        s = -np.min(dot(delta, n[i, None]), axis=1)
        delta = cur[f[i]] - cur[f[j]].mean(1, keepdims=True)
        t = -np.min(dot(delta, n[j, None]), axis=1)
        ids = np.concatenate([f[i], f[j]], axis=1)
        local = np.mean(h[ids], axis=1)
        push = np.clip(
            0.45 * np.maximum(s, t) + 0.25 * local, 0.22 * local, 0.62 * local
        )
        # A common separating direction avoids drifting tangentially in opposite folds.
        direction = unit(n[i] - n[j])
        impulse = direction * push[:, None]
        target = np.zeros_like(cur)
        weight = np.zeros(len(v))
        np.add.at(target, f[i].ravel(), -impulse.repeat(3, 0))
        np.add.at(target, f[j].ravel(), impulse.repeat(3, 0))
        np.add.at(weight, ids.ravel(), 1.0)
        selected = weight > 0
        target /= np.maximum(weight[:, None], 1.0)
        move = lu.solve(target) * 0.68
        # Narrow folded strips can have cancelling normals. Fair the strip itself.
        overlap = abs(d).T @ (abs(d) @ selected.astype(float)) > 0
        fair = -(L @ cur) / L.diagonal()[:, None]
        gain = (0.17 if step < 3 else 0.31) * overlap + 0.17 * selected
        if protected is not None:
            gain *= 1.0 - protected
        cur += move + fair * gain[:, None]
    return cur, history


def budget_skin(x, influences=4, reduction="hard"):
    """Keep up to k influences in the portable cage.

    With falloff, subtract the first excluded weight before normalising.
    A bone enters or leaves the active set at zero, even when two very
    close points lie on opposite sides of a ranking change. Shrinkage
    is shared by the remaining bones. Keep the historical hard cut
    available for comparison with published studies.
    """
    if reduction not in ("hard", "falloff", "compact", "taper"):
        raise ValueError(f"Unknown weight reduction {reduction}")
    if influences < 0:
        raise ValueError("A skin influence budget must be non-negative")
    x = np.maximum(x, 0.0)
    if not np.all(np.isfinite(x)) or np.any(x.max(axis=1) <= 0):
        raise ValueError("Every vertex needs at least one finite positive weight")
    if 0 < influences < x.shape[1]:
        if reduction in ("falloff", "compact", "taper"):
            cutoff = np.partition(x, -influences - 1, axis=1)[:, -influences - 1]
            if reduction == "compact":
                # Suppress the very long tails of diffusion. Keep at least
                # half the strongest weight when setting this lower bound.
                cutoff = np.maximum(cutoff, np.minimum(0.012, 0.5 * x.max(1)))
            y = np.maximum(x - cutoff[:, None], 0.0)
            if reduction == "compact":
                # Smooth onset with zero derivative at the edge of support.
                y = y * y / (y + 0.008)
            if reduction == "taper":
                # Keep the full set of strong influences at mobile folds.
                # Truncate the diffused tails and ease the transition.
                t = np.clip((y - 0.002) / 0.012, 0.0, 1.0)
                y *= t * t * (3 - 2 * t)
            # If the largest k+1 weights all tie no continuous k-sparse
            # choice exists. Pick the first k maxima in bone order.
            tied = y.max(axis=1) == 0
            if np.any(tied):
                take = np.argsort(-x[tied], axis=1, kind="stable")[:, :influences]
                y[np.flatnonzero(tied)[:, None], take] = 1.0
            x = y
        else:
            take = np.argpartition(-x, influences - 1, axis=1)[:, :influences]
            active = np.zeros_like(x, dtype=bool)
            np.put_along_axis(active, take, True, axis=1)
            x[~active] = 0.0
    if reduction == "hard":
        x[x < 0.0008] = 0.0
    norm = x.sum(axis=1, keepdims=True)
    if np.any(norm <= 0):
        raise ValueError("Skin reduction removed every weight at a vertex")
    return x / norm


def smooth_skin(v, q, w, names, sigma=0.026, influences=4, reduction="hard"):
    """Geodesic diffusion, shorter radius at small articulations. Preserve convex weights."""
    a, b, d = adjacency(q, len(v))
    area = surface_spacing(d, v)
    h = np.sqrt(area)
    edge = (
        np.clip(
            0.5 * (h[a] + h[b]) / np.maximum(1.0e-6, np.linalg.norm(d @ v, axis=1)),
            0.2,
            3.0,
        )
        ** 1.25
    )
    L = d.T @ sparse.diags(edge) @ d
    radii = np.array(
        [
            0.003
            if "Hand" in k and not k.endswith("Hand")
            else 0.009
            if k.endswith("Hand")
            else 0.013
            if ("Foot" in k or "ToeBase" in k)
            else 0.007
            if k == "Head"
            else 0.019
            if "ForeArm" in k
            else sigma
            for k in names
        ]
    )
    pin = area / (w @ radii) ** 2
    lu = splu((L + sparse.diags(pin)).tocsc())
    x = lu.solve(w * pin[:, None])
    return budget_skin(x, influences, reduction)
