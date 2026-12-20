"""Preserve observed image support during a proposed mesh update.

Trace native rays through two versions of the *same* triangulation. Loss
of a covered source pixel constrains its old triangle. A spill into clear
background constrains its new triangle. Spread those bounds on the mesh,
never across air. Repeat to catch a changed owner, and report any defects
that remain. The export path must still remeasure the complete mesh.
"""

import numpy as np
from depth.section import raster_camera
from projected_bounds import spread


def witnesses(original, current, mask, *, spill=True):
    """Transport disappearing and newly exposed owners in opposite directions."""
    if original.shape != current.shape or mask.shape != current.shape:
        raise ValueError("Mismatched sensor grids")
    seen = original >= 0
    now = current >= 0
    lost = seen & ~now & mask
    outside = ~seen & now & ~mask
    previous = original[lost]
    new = current[outside]
    ids = np.r_[previous, new] if spill else previous
    return np.unique(ids), dict(
        lost=len(previous),
        added=int(np.sum(~seen & now & mask)),
        spill=len(new),
        withdrawn=int(np.sum(seen & ~now & ~mask)),
    )


def render(points, t, e):
    h, w = e.domain.shape
    f, _, _ = raster_camera(
        e.camera, np.float32(e.camera.project(points)), t, w, h, exterior_only=True
    )
    return f


def detect(v, t, proposed, images, *, spill=True):
    seed = np.zeros((len(images), len(v)), bool)
    stats = {}
    for pick, e in enumerate(images):
        f = render(v, t, e)
        g = render(proposed, t, e)
        ids, report = witnesses(f, g, e.domain, spill=spill)
        seed[pick, t[ids]] = True
        stats[e.name] = report
    return seed, stats


def taper(x):
    # Vanishing first and second derivatives at both ends.
    return x**3 * (10.0 + x * (6.0 * x - 15.0))


def constrain(v, t, dx, images, owners, width):
    """Constrain sensor position, preserving motion along a single ray.

    A second nonparallel ray through the same vertex removes that final
    degree of freedom. Away from the witnesses each camera contributes a
    penalty on the two perpendicular components, decaying over the surface.
    Combine the penalties before solving so the last view cannot overrule
    any existing constraint. For one image the transverse motion is scaled
    by the same taper as the isotropic bound.
    """
    from scipy.sparse.csgraph import dijkstra
    from projected_bounds import metric
    from transverse import rays

    graph = metric(v, t)
    eye = np.eye(3)
    h = np.broadcast_to(eye, (len(v), 3, 3)).copy()
    locked = np.zeros(len(v), bool)
    axis = np.zeros_like(v, dtype=float)
    active = np.zeros(len(v), bool)
    for image, fixed in zip(images, owners, strict=True):
        if not fixed.any():
            continue
        distance = dijkstra(
            graph,
            directed=False,
            indices=np.flatnonzero(fixed),
            limit=width,
            min_only=True,
        )
        j = np.flatnonzero(distance < width)
        active[j] = True
        direction = rays(image.camera, v[j].astype(float))
        direction = direction / np.linalg.norm(direction, axis=1)[:, None]
        hard = fixed[j]
        ix = j[hard]
        r = direction[hard]
        crossing = locked[ix] & (np.abs((r * axis[ix]).sum(1)) < 1 - 1.0e-12)
        axis[ix] = r
        axis[ix[crossing]] = 0.0
        locked[ix] = True
        if hard.all():
            continue
        m = j[~hard]
        u = direction[~hard]
        a = taper(distance[m] / width)
        w = np.maximum(0.0, 1.0 - a) / np.maximum(a, 1.0e-9)
        h[m] += w[:, None, None] * (eye - u[:, :, None] * u[:, None, :])
    out = dx.copy()
    free = active & ~locked
    if free.any():
        out[free] = np.linalg.solve(h[free], dx[free, :, None])[:, :, 0]
    if locked.any():
        d = axis[locked]
        b = np.einsum("ij,ijk,ik->i", d, h[locked], d)
        z = np.divide((dx[locked] * d).sum(1), b, out=np.zeros_like(b), where=b > 0)
        out[locked] = d * z[:, None]
    return out


def protect(
    v, t, dx, images, span, *, width=0.36, passes=2, spill=True, directional=False
):
    """Reproject each attempt and count remaining visibility changes.

    By default stop all motion of the affected triangles. With directional
    constraints a triangle may still move in depth. In either case evaluate
    all the images again to catch a change of owner or a newly exposed spill.
    """
    if (
        dx.shape != v.shape
        or not len(t)
        or not np.isfinite(dx).all()
        or width <= 0
        or span <= 0
        or passes < 1
        or not images
        or len({e.name for e in images}) != len(images)
    ):
        raise ValueError("Invalid ray bounds")
    hold = np.zeros((len(images), len(v)), bool)
    current = dx
    history = []
    for k in range(passes + 1):
        ids, stats = detect(v, t, v + current, images, spill=spill)
        pinned = hold.any(0)
        new = ids & ~(hold if directional else pinned)
        history.append(
            dict(views=stats, fixed=int(pinned.sum()), new=int(new.any(0).sum()))
        )
        if not new.any() or k == passes:
            break
        hold |= new
        if directional:
            current = constrain(v, t, dx, images, hold, width * span)
        else:
            fixed = hold.any(0)
            distance = spread(v, t, (~fixed).astype(float), width * span, 0)
            current = (dx * taper(distance)[:, None]).astype(dx.dtype)
            if current[fixed].any():
                raise ValueError("Unpinned a witnessed triangle")
    return current, dict(iterations=history, uncorrected=int(ids.any(0).sum()))


def fixed_solve(system, load, fixed, sweeps):
    """Eliminate rows and columns. A zero load alone leaves a vertex free."""
    from scipy import sparse
    from scipy.sparse.linalg import cg

    if (
        system.shape != (len(load), len(load))
        or fixed.shape != load.shape
        or fixed.dtype != np.bool_
        or load.ndim != 1
        or sweeps < 1
    ):
        raise ValueError("Invalid constrained system")
    free = ~fixed
    x = np.zeros_like(load)
    if not free.any():
        return x, 0.0
    H = system[free][:, free] if fixed.any() else system
    b = load[free]
    pre = sparse.diags(1.0 / np.maximum(H.diagonal(), 1.0e-10), format="csr")
    y, code = cg(H, b, M=pre, rtol=0.0008, maxiter=sweeps)
    if code < 0 or not np.isfinite(y).all():
        raise ValueError("Failed constrained solve")
    x[free] = y
    return x, float(np.linalg.norm(H @ y - b) / max(1.0e-11, np.linalg.norm(b)))


def constrained(
    v, t, images, axis, system, load, *, sweeps, cap, gain, passes=3, spill=True
):
    """Solve with the active first-hit constraints inside the stiffness matrix.

    Every previously disallowed motion stays fixed on successive solves.
    Re-trace all views after every solve. A candidate still needs independent
    verification after protection, closure and export.
    """
    if not images or cap <= 0.0 or passes < 1 or axis.shape != v.shape:
        raise ValueError("Missing views or invalid displacement scale")
    fixed = np.zeros(len(v), bool)
    history = []
    for k in range(passes + 1):
        value, residual = fixed_solve(system, load, fixed, sweeps)
        dx = axis * (gain * cap * np.tanh(value / cap))[:, None]
        owners, stats = detect(v, t, v + dx, images, spill=spill)
        active = owners.any(0)
        fresh = active & ~fixed
        summary = {
            key: sum(row[key] for row in stats.values())
            for key in ("lost", "added", "spill", "withdrawn")
        }
        history.append(
            dict(
                residual=residual,
                fixed=int(fixed.sum()),
                new=int(fresh.sum()),
                **summary,
                views=stats,
            )
        )
        if not fresh.any() or k == passes:
            break
        fixed |= active
    return dx, dict(
        iterations=history,
        maximum=float(abs(value).max()),
        uncorrected=int(active.sum()),
    )
