"""Source-only global camera adjustment from intersection of silhouette cones.

Along each measured contour ray choose the point with the smallest worst
spill into another camera's background. At an interior minimum of a maximum
the two limiting slopes bracket zero. Combine their derivatives with weights
that cancel the free depth. One smooth bottleneck needs only one derivative.
This avoids deciding in advance which other views have the same silhouette.
"""

from dataclasses import replace
import numpy as np
import cv2
from outline_probe import search
from depth.shell.calibrate import camera_at


def balance(d, along, tolerance):
    """Convex weights for the limiting cut. Flat and tied solutions are valid."""
    if len(d) < 1 or d.shape != along.shape or d.ndim != 2:
        raise ValueError("Missing or incompatible tangents")
    idx = np.arange(len(d))
    worst = np.max(d, axis=1)
    gap = worst[:, None] - d
    accept = gap <= tolerance
    pos = accept & (along >= 0.0)
    neg = accept & (along <= 0.0)
    a = np.where(pos, d, -np.inf).argmax(1)
    b = np.where(neg, d, -np.inf).argmax(1)
    w = np.zeros_like(d, dtype=float)
    both = pos.any(1) & neg.any(1)
    delta = along[idx, a] - along[idx, b]
    use = both & (delta > 1.0e-10)
    r = idx[use]
    w[r, a[use]] = -along[r, b[use]] / delta[use]
    w[r, b[use]] = 1.0 - w[r, a[use]]
    # With a single limiting view (a smooth tangency), or co-planar
    # parallel rays, the envelope derivative is that view's derivative.
    r = idx[~use]
    w[r, d[r].argmax(1)] = 1.0
    return w


def screen(src, xy):
    x, y = np.float32(xy.T)
    h, w = src.mask.shape
    sdf = cv2.remap(
        src.sdf, x[None], y[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )[0]
    off = np.maximum(-xy, xy - [w - 1, h - 1]).clip(min=0.0)
    spill = np.linalg.norm(off, axis=1)
    return np.where(
        spill > 0.0, np.hypot(spill / src.camera.scale, np.minimum(sdf, 0.0)), -sdf
    )


def projection(c, p):
    """Derivative of a sensor coordinate pair with respect to a world point."""
    axes = c.R[:2] * np.array([[c.scale], [-c.scale * getattr(c, "aspect", 1.0)]])
    k = getattr(c, "inverse_distance", 0.0)
    if not k:
        return np.broadcast_to(axes, (len(p), 2, 3))
    points = p - c.origin
    z = points @ c.R[2]
    inv = 1.0 / (1.0 - k * z)
    if np.any(inv <= 0.0):
        raise ValueError("Witness behind another camera")
    uv = (points @ axes.T) * inv[:, None]
    return (axes[None] + k * uv[:, :, None] * c.R[2]) * inv[:, None, None]


def sample(i, images, pivot, span, xy, *, steps=97):
    """Best position and limiting views for one set of measured rays."""
    a = images[i]
    other = [b for j, b in enumerate(images) if j != i]
    value, depth, _ = search(a, xy, other, pivot, span * 3.0, samples=steps, polish=3)
    return value, depth


def differential(i, images, perturbed, xy, depth, span, delta):
    cam = images[i].camera
    q = np.column_stack([xy, depth])
    p = cam.unproject(q)
    ray = cam.unproject(q + [0.0, 0.0, 1.0]) - p
    dp = np.stack([(other.unproject(q) - p) / delta for other in perturbed[i]], axis=-1)
    # Finite differences only of the six global camera parameters. Surface
    # depth is eliminated analytically and no image warp is available.
    order = [j for j in range(len(images)) if j != i]
    B = len(order)
    dish = np.empty((len(xy), B))
    direction = np.empty((len(xy), B, 3))
    screen_grad = np.empty((len(xy), B, 2))
    positions = np.empty_like(screen_grad)
    for k, j in enumerate(order):
        b = images[j]
        uv = b.camera.project(p)[:, :2]
        positions[:, k] = uv
        dish[:, k] = screen(b, uv)
        step = max(1.0, 0.006 * span * b.camera.scale)
        grad = screen_grad[:, k]
        for axis in (0, 1):
            d = np.eye(2)[axis] * step
            grad[:, axis] = (screen(b, uv + d) - screen(b, uv - d)) / (2.0 * step)
        direction[:, k] = np.einsum("ni,nij->nj", grad, projection(b.camera, p))
    along = np.einsum("nki,ni->nk", direction, ray)
    weights = balance(dish, along, 0.0018 * span)
    jac = np.zeros((len(p), len(images), 6))
    jac[:, i] = np.einsum("nki,nk,nij->nj", direction, weights, dp)
    for k, j in enumerate(order):
        take = weights[:, k] > 0
        if not np.any(take):
            continue
        pos = positions[take, k]
        pts = p[take]
        du = np.stack(
            [(cam.project(pts)[:, :2] - pos) / delta for cam in perturbed[j]], axis=-1
        )
        jac[take, j] = (
            np.einsum("ni,nij->nj", screen_grad[take, k], du) * weights[take, k, None]
        )
    return jac.reshape(len(p), -1)


def poses(sources, x, pivot, span):
    return [
        a
        if i == 0 or not np.any(v)
        else replace(a, camera=camera_at(a.camera, np.r_[v, 0.0], pivot, span))
        for i, (a, v) in enumerate(zip(sources, x))
    ]


def lines(images, pivot, span, coords, steps):
    return [
        sample(i, images, pivot, span, q, steps=steps) for i, q in enumerate(coords)
    ]


def linear(sources, values, pivot, span, coords, images, state, delta=1.0e-5):
    perturbed = [
        [camera_at(a.camera, np.r_[v + f * delta, 0.0], pivot, span) for f in np.eye(6)]
        for a, v in zip(sources, values)
    ]
    for i, ((spill, depth), q) in enumerate(zip(state, coords)):
        take = spill > 0.0
        if take.any():
            yield differential(i, images, perturbed, q[take], depth[take], span, delta)


def cost(errors, kind):
    if kind == "soft":
        w = 1.0 / np.sqrt(1.0 + errors**2)
        return 2.0 * np.sum(1.0 / w - 1.0), w
    if kind == "cauchy":
        return np.log1p(errors**2).sum(), 1.0 / (1.0 + errors**2)
    if kind == "tukey":
        v = (1.0 - errors**2).clip(min=0.0)
        return ((1.0 - v**3) / 3.0).sum(), v**2
    raise ValueError("Unknown loss")


def outline_fit(
    sources,
    span,
    *,
    spacing=0.05,
    steps=97,
    limit=(0.044, 0.047, 0.034, 0.027, 0.039, 0.037),
    weight=0.04,
    scale=0.045,
    iters=10,
    loss="cauchy",
    debug=False,
    extra=None,
):
    if (
        len(sources) < 2
        or len(set(a.key for a in sources)) != len(sources)
        or len(limit) != 6
        or span <= 0.0
        or spacing <= 0.0
        or np.any(np.asarray(limit) <= 0.0)
        or weight <= 0
        or scale <= 0
    ):
        raise ValueError("Invalid cameras or parameters")
    pivot = np.median(
        [
            s.camera.unproject(np.r_[s.path.mean(axis=0), s.camera.offset[2]])
            for s in sources
        ],
        axis=0,
    )
    coords = []
    for a in sources:
        uv = a.path[:: max(1, round(a.camera.scale * span * spacing))]
        block = np.floor(uv / (span * a.camera.scale * 0.15)).astype(int)
        coords.append(uv[(3 * block[:, 0] + block[:, 1]) % 5 != 1])
    if not all(map(len, coords)):
        raise ValueError("Insufficient independent silhouette samples")
    values = np.zeros((len(sources), 6))
    prior = weight * np.concatenate([len(q) / np.asarray(limit) ** 2 for q in coords])
    reg = np.diag(prior)
    radius = scale * span

    def objective(x):
        images = poses(sources, x, pivot, span)
        state = lines(images, pivot, span, coords, steps)
        errors = np.concatenate([d[d > 0.0] for d, z in state]) / radius
        data, w = cost(errors, loss)
        tot = data + np.dot(x.ravel() ** 2, prior)
        report = (tot, float(data), int(len(errors)), np.max(np.abs(x)))
        return tot, report, images, state, errors, w

    history = []
    current = objective(values)
    for _ in range(iters):
        score, log, images, state, errors, w = current
        if debug:
            print("Witness", np.round(log, 5).tolist(), flush=True)
        history.append(list(map(float, log)))
        if not len(errors):
            break
        J = (
            np.vstack(list(linear(sources, values, pivot, span, coords, images, state)))
            / radius
        )
        H = J.T @ (w[:, None] * J) + reg
        g = J.T @ (w * errors) + prior * values.ravel()
        if extra is not None:
            extra(H, g, values, images, pivot, span)
        H += np.diag(0.04 * np.diag(H))
        step = np.zeros_like(values)
        step.ravel()[6:] = np.linalg.solve(H[6:, 6:], -g[6:])
        if np.max(np.abs(step)) < 1.0e-5:
            break
        for frac in [1.0, 0.5, 0.25, 0.125]:
            trial = np.clip(
                values + frac * step, -2.5 * np.asarray(limit), 2.5 * np.asarray(limit)
            )
            candidate = objective(trial)
            if candidate[0] < score:
                current, values = candidate, trial
                break
        else:
            break
    return current[2], dict(
        pivot=pivot.tolist(),
        changes=values.tolist(),
        history=history,
        objective=current[0],
        samples=[len(q) for q in coords],
        cameras={a.key: a.camera.record() for a in current[2]},
    )
