"""Weight bearing and regional soft tissue on a continuous, rigged skin.

The contact lobe is a sculpt assumption at rest. The foot bones are free to
leave the plane. No per-frame pin or world constraint is installed here.
"""

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from base import unit, ramp, normals
from harness.surface import adjacency, surface_spacing, dot
from harness.elastic import all_halves, jacobian


def plant_skin(v, weights, names):
    """Eliminate knee-dependent sole drift without freezing the toe hinge."""
    if weights.shape != (len(v), len(names)):
        raise ValueError("Check skin size")
    w = weights.copy()
    for side, sign in [("Left", 1), ("Right", -1)]:
        leg, foot, toe = [
            list(names).index(side + k) for k in ("Leg", "Foot", "ToeBase")
        ]
        keep = (
            (v[:, 0] * sign > 0) & (v[:, 1] < 0.095) & (w[:, foot] + w[:, toe] > 0.025)
        )
        transfer = w[keep, leg] * ramp(0.092, 0.034, v[keep, 1])
        w[keep, foot] += transfer
        w[keep, leg] -= transfer
    return w


def corrective_envelope(v, bones):
    """Suppress only the tail of a pose corrective below the ankle."""
    h = np.where(v[:, 0] > 0, bones["LeftFoot"][0, 1], bones["RightFoot"][0, 1])
    if not np.all(h > 0):
        raise ValueError("Ground frame must be registered before shaping")
    return ramp(0.42, 0.93, v[:, 1] / h)


def anchors(vertices, movement, skeleton):
    """Estimate the motion of the internal hinge from an affine neighbourhood."""
    joints = {k: v.copy() for k, v in skeleton.items()}
    for side in ("Left", "Right"):
        toe, foot = joints[side + "ToeBase"], joints[side + "Foot"]
        if np.linalg.norm(toe[0] - foot[1]) > 1.0e-6:
            raise ValueError("Discontinuous skeleton")
        for idx, radius in enumerate((0.024, 0.016)):
            diff = (vertices - toe[idx]) / radius
            weight = np.exp(-0.5 * dot(diff, diff))
            if weight.sum() < 3:
                raise ValueError("Missing surface around toe hinge")
            a = np.column_stack([np.ones(len(diff)), diff])
            W = a.T * weight
            toe[idx] += np.linalg.solve(W @ a + 0.001 * np.eye(4), W @ movement)[0]
        foot[1] = toe[0]
    return joints


def contact(y, floor, pressure, stiffness=0.12, sigma=0.00026):
    """Monotonic pressure profile with bounded compression at the plantar pads."""
    if pressure < 0 or not 0 < stiffness <= 1 or sigma <= 0:
        raise ValueError("Check load parameters")
    plane = floor + pressure
    return y + (1 - stiffness) * sigma * np.logaddexp(0.0, (plane - y) / sigma)


def crowd(x, q, fields, distance=0.00029, spread=0.0014):
    """Grow soft tissue where opposing phalanges leave room, preserving a gap."""
    import bpy  # noqa: F401
    from mathutils.bvhtree import BVHTree
    from base import triangles

    n = normals(x, q)
    target = np.zeros_like(n)
    bound = np.full(len(n), np.inf)
    t = triangles(q)
    for ch in [fields[:, :8], fields[:, 8:]]:
        for i in range(5):
            support = ch[:, i]
            ids = np.flatnonzero(support > 0.32)
            other = np.maximum(
                ch[:, i - 1] if i > 0 else 0, ch[:, i + 1] if i < 4 else 0
            )
            select = t[other[t].mean(1) > 0.38]
            tree = BVHTree.FromPolygons(x.tolist(), select.tolist(), all_triangles=True)
            data = np.array([tree.find_nearest(y)[-1] for y in x[ids]])
            mask = ramp(0.34, 0.95, support[ids])
            # Less stiffness in the sides and pulp. Keep the nail and bed together.
            z = n[ids]
            radial = ramp(0.98, 0.15, np.abs(z[:, 1]))
            amplitude = (
                spread * mask * (0.3 + 0.7 * radial) * ramp(0.003, 0.011, x[ids, 1])
            )
            amplitude *= 0.86 + 0.36 * ramp(0, 1, np.abs(z[:, 0]))
            # Blend rather than clamp the amplitude near another pad.
            gap = 0.448 * np.maximum(0, data - distance)
            amplitude = (
                amplitude * gap / np.maximum((gap**4 + amplitude**4) ** 0.25, 1.0e-8)
            )
            bound[ids] = np.minimum(bound[ids], gap)
            target[ids] += amplitude[:, None] * z * [1.0, 0.34, 0.73]
    disp = diffuse(x, q, target, 0.00195)
    length = np.linalg.norm(disp, axis=1)
    keep = np.minimum(1.0, bound / np.maximum(length, 1.0e-8))
    return disp * keep[:, None] * ramp(0.06, 0.041, x[:, 1, None])


def diffuse(x, q, target, radius):
    """Elastic strain smoothing on both triangle diagonals with local support."""
    from harness.surface import linear

    J, area = jacobian(x, all_halves(q))
    D = adjacency(q, len(x))[-1]
    h = surface_spacing(D, x)
    strain = (
        0.5 * J.T @ sparse.diags(np.maximum(0.05 * np.median(h), area).repeat(2)) @ J
    )
    pin = h / radius**2
    return linear((strain + sparse.diags(pin)).tocsr(), target * pin[:, None])


def perimeter(q):
    e = np.sort(np.stack([q, np.roll(q, 1, 1)], -1).reshape(-1, 2), 1)
    keys = e[:, 0].astype(np.int64) << 32 | e[:, 1]
    _, first, count = np.unique(keys, return_counts=True, return_index=True)
    return e[first[count == 1]]


def plates(x, q, mark, amount=1.0):
    """Rounded lateral fold, thin cuticle and a free edge on each existing nail bed."""
    if not len(mark) or len(mark) != len(q) or np.any(mark < 0):
        raise ValueError("Invalid plate map")
    n = normals(x, q)
    move = np.zeros_like(n)
    # Construct one local chart per connected plate. A nearby finger can be
    # closer in space than another point on the same finger.
    for j in np.unique(mark[mark > 0]):
        patch = q[mark == j]
        loc = np.unique(patch)
        rim = perimeter(patch)
        if len(rim) < 8:
            raise ValueError("Refine nail boundary")
        i0, i1 = rim.T
        size = np.sum(np.linalg.norm(x[i1] - x[i0], axis=1))
        scale = np.clip(size / 0.035, 0.61, 1.31)
        mask = np.zeros(len(x), bool)
        mask[loc] = True
        reach = mask.copy()
        for _ in range(9):
            reach[q[reach[q].any(1)].ravel()] = True
        idx = np.flatnonzero(reach)
        # Distance to a sampled curve, not to the pixel centres of a texture.
        samples = np.linspace(0, 1, 6, endpoint=False)[None, :, None]
        path = (x[i0, None] + (x[i1] - x[i0])[:, None] * samples).reshape(-1, 3)
        dist = cKDTree(path).query(x[idx])[0]
        dist = np.where(mask[idx], dist, -dist) / (0.001 * scale)
        # Smooth the signed distance rather than smoothing the finished trench.
        # Irregular quads and valence changes can otherwise stamp a tooth in it.
        width = 0.00048 * scale
        tree = cKDTree(x[idx])
        K = tree.sparse_distance_matrix(tree, 2.7 * width, output_type="coo_matrix")
        K.data = np.exp(-0.5 * (K.data / width) ** 2)
        dist = (K @ dist) / np.asarray(K.sum(axis=1)).ravel()
        centre = unit(n[loc].mean(0))
        forward = unit(np.array([0.0, 0.0, 1.0]) - centre[2] * centre)
        near = dot(x[idx] - x[loc].mean(0), forward) / (0.001 * scale)
        end = ramp(0.4, 3.8, near)
        gate = ramp(0.22, 0.74, dot(n[idx], centre))

        def gaussian(u, r):
            return np.exp(-0.5 * ((dist - u) / r) ** 2)

        lip = 0.16 * ramp(-0.21, 0.56, dist) + 0.144 * end * gaussian(0.30, 0.39)
        trough = -(0.212 + 0.079 * end) * gaussian(-0.14, 0.28)
        fold = 0.12 * (1.0 - end) * gaussian(-0.84, 0.39)
        shield = (0.28 + 0.72 * gate) * (1.0 + 0.22 * end)
        d = amount * scale * 0.001 * shield * (lip + trough + fold)
        move[idx] += d[:, None] * (0.68 * n[idx] + 0.32 * centre)
    return move


def bed_fit(xy, weight=None):
    """Fit the outline of a curved, rounded plate in a tangent frame, in mm."""
    from scipy.optimize import least_squares

    xy = np.asarray(xy)
    if xy.shape[0] < 8 or xy.shape[1] != 2:
        raise ValueError("Check perimeter samples")
    mean = (xy.min(0) + xy.max(0)) / 2
    radius = np.ptp(xy, 0) * 0.5
    if radius.min() < 0.25:
        raise ValueError("Degenerate plate")
    if weight is None:
        weight = np.ones(len(xy))

    def error(params):
        return np.r_[
            bed_coordinates(xy, params)[0] * np.sqrt(weight / weight.sum()),
            0.29 * (params[:2] - mean),
            0.13 * (params[2:4] - radius),
            0.34 * params[4],
        ]

    res = least_squares(
        error,
        np.r_[mean, radius, 0.0],
        bounds=(
            np.r_[mean - 0.46 * radius, 0.67 * radius, -0.63],
            np.r_[mean + 0.46 * radius, 1.28 * radius, 0.63],
        ),
    )
    if not res.success:
        raise ValueError("Unstable plate fit")
    return res.x


def bed_coordinates(xy, fit):
    x, y, a, b, angle = fit
    if min(a, b) <= 0:
        raise ValueError("Positive radius required")
    c, s = np.cos(angle), np.sin(angle)
    u, t = ((xy - [x, y]) @ np.array([[c, -s], [s, c]]) / [a, b]).T
    # More rounded near the root, a broad, gently curved free edge distally.
    p = 2.28 + 1.24 * ramp(-0.62, 0.65, t)
    r = (np.abs(u) ** p + np.abs(t) ** p) ** (1 / p)
    co = np.arctan2(t, u)
    scale = 1.0 / np.hypot(np.cos(co) / a, np.sin(co) / b)
    return (1 - r) * scale, u, t


def domes(x, q, mark, amount=1.0, width=1.04):
    """Fit a shallow vault inside each rounded cuticle with a thin distal rim."""
    if len(q) != len(mark) or width <= 0:
        raise ValueError("Check nail masks")
    n = normals(x, q)
    delta = np.zeros_like(n)
    a, b, c, d = x[q].transpose(1, 0, 2)
    masses = np.linalg.norm(np.cross(a - c, b - d), axis=1)
    area = np.bincount(q.ravel(), weights=masses.repeat(4), minlength=len(x))
    del a, b, c, d
    for k in np.unique(mark[mark > 0]):
        patch = q[mark == k]
        loc = np.unique(patch)
        rim = perimeter(patch)
        i, j = rim.T
        length = np.linalg.norm(x[i] - x[j], axis=1)
        origin = np.average((x[i] + x[j]) * 0.5, axis=0, weights=length)
        centre = unit(n[loc].mean(0))
        forward = unit(np.array([0.0, 0.0, 1.0]) - centre[2] * centre)
        axes = np.column_stack([np.cross(centre, forward), forward, centre])
        frame = ((x[i] + x[j]) * 0.5 - origin) @ axes * 1.0e3
        fit = bed_fit(frame[:, :2], length)
        # Restrict the adjustment topologically.
        region = np.zeros(len(x), bool)
        region[loc] = True
        for _ in range(17):
            region[q[region[q].any(1)].ravel()] = True
        idx = np.flatnonzero(region)
        local = (x[idx] - origin) @ axes * 1.0e3
        fit[2] *= width
        fit[3] *= 0.937
        d, u, t = bed_coordinates(local[:, :2], fit)
        scale = np.clip((fit[2] + fit[3]) / 10, 0.64, 1.22)
        d = d / scale
        tip = ramp(0.23, 0.88, t)
        gate = ramp(0.10, 0.52, dot(n[idx], centre)) * ramp(
            -2.2, -0.33, local[:, 2] / scale
        )
        # Fit a gently varying curvature to the upper bed. Squared deviations
        # can otherwise sharpen an irregularity in the underlying template.
        B = np.stack([np.ones(len(t)), u, t, u * t, u * u, t * t], axis=1)
        valid = gate * ramp(-0.5, 1.1, d)
        area_weight = valid * np.sqrt(area[idx])
        quad = np.linalg.lstsq(
            B * area_weight[:, None], local[:, 2] * area_weight, rcond=None
        )[0]
        soften = ramp(-0.13, 1.1, d) * np.clip(
            B @ quad - local[:, 2], -0.29 * scale, 0.29 * scale
        )

        def roll(c, b):
            return np.exp(-0.5 * ((d - c) / b) ** 2)

        lip = 0.114 * ramp(-0.16, 0.52, d) + (0.06 + 0.13 * tip) * roll(0.36, 0.38)
        line = -(0.138 + 0.106 * tip) * roll(-0.13, 0.305)
        side = 0.113 * (1.0 - tip) * roll(-0.76, 0.39)
        h = scale * (lip + line + side) + 0.76 * soften
        delta[idx] += (
            amount * (0.001 * h * gate)[:, None] * (0.23 * n[idx] + 0.77 * centre)
        )
    return delta
