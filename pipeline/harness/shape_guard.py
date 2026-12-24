"""Keep a fitted body near its measured shape without inverting material patches.

The same standard frame in the same stance supplies the local reference.
No camera pixels, garment regions, sex, age or character names enter the solve.
"""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from base import unit, triangles
from harness.surface import adjacency, surface_spacing, dot, oriented_area, unpinch
from harness.contact import relax, crossings
from harness.elastic import all_halves, jacobian, penalty, stretches, limit_operator


def inspect(v, q, rest):
    t = all_halves(q)
    j, _ = jacobian(rest, t)
    g = j @ v
    lo, hi, *_ = stretches(g)
    orient = dot(np.cross(g[::2], g[1::2]), unit(oriented_area(rest, t)))
    return dict(
        pairs=len(crossings(v, triangles(q))),
        min_projected=round(float(orient.min()), 5),
        reversed=int((orient <= 0.0).sum()),
        compressed=int((lo < 0.35).sum()),
        extended=int((hi > 2.1).sum()),
        principal=[round(float(lo.min()), 5), round(float(hi.max()), 5)],
    )


def separators(p, faces, pairs):
    """Fixed separating axes from the nonintersecting frame, per contact pair."""
    u, v = faces[pairs].transpose(1, 0, 2)
    a = p[u]
    b = p[v]
    ea = np.roll(a, -1, 1) - a
    eb = np.roll(b, -1, 1) - b
    axes = np.stack((np.cross(ea[:, 0], ea[:, 1]), np.cross(eb[:, 0], eb[:, 1])), 1)
    crossed = np.cross(ea[:, :, None], eb[:, None]).reshape(-1, 9, 3)
    # Edge perpendiculars handle coplanar disjoint triangles.
    pool = np.concatenate(
        (axes, crossed, np.cross(axes[:, 0, None], ea), np.cross(axes[:, 1, None], eb)),
        axis=1,
    )
    pool = unit(np.concatenate((pool, -pool), axis=1))
    score = (pool @ a.swapaxes(1, 2)).min(2) - (pool @ b.swapaxes(1, 2)).max(2)
    j = score.argmax(1)
    i = np.arange(len(j))
    n = pool[i, j]
    if (score[i, j] < -1.0e-9).any():
        raise ValueError("Reference triangles intersect")
    x = np.repeat(u, 3, 1).ravel()
    y = np.tile(v, (1, 3)).ravel()
    coeff = sparse.csr_matrix(
        (
            np.tile([1.0, -1.0], len(x)),
            (np.arange(len(x)).repeat(2), np.column_stack([x, y]).ravel()),
        ),
        shape=(len(x), len(p)),
    )
    return (
        coeff,
        n.repeat(9, axis=0),
        np.clip(0.6 * score[i, j], 0.00012, 0.00036).repeat(9),
    )


def preserve(v, q, rest, *, steps=135, floor=0.55, ceiling=1.62, companion=None):
    """Solve a small nonlinear strain penalty on both diagonals and their limit.

    The area term uses the corresponding *reference* normal, so an already
    folded triangle cannot specify the direction we attempt to preserve.
    """
    if (
        v.shape != rest.shape
        or v.ndim != 2
        or v.shape[1] != 3
        or not np.isfinite(v).all()
        or not np.isfinite(rest).all()
    ):
        raise ValueError("Check geometry")
    a, b, d = adjacency(q, len(rest))
    t = all_halves(q)
    h2 = surface_spacing(d, rest)
    candidates = np.zeros(len(v), bool)
    terms = []
    planes = []
    f = triangles(q)
    for op in [sparse.eye(len(rest), format="csr"), limit_operator(q, len(rest))]:
        j, area = jacobian(op @ rest, t)
        j = j @ op
        n = unit(oriented_area(op @ rest, t))
        g = j @ v
        lo, hi, *_ = stretches(g)
        area_ratio = dot(np.cross(g[::2], g[1::2]), n)
        seeds = (lo < floor - 0.08) | (hi > ceiling + 0.12) | (area_ratio <= 0.20)
        candidates[t[seeds]] = True
        terms.append((j, n, area))
        pairs = crossings(op @ v, f)
        if len(pairs):
            coeff, axis, separation = separators(
                op @ (rest if companion is None else companion), f, pairs
            )
            planes.append((coeff @ op, axis, separation))
            candidates[f[pairs]] = True
    if not candidates.any():
        return v.copy(), dict(active=0)
    # Retain contiguous support around the offending triangle, including
    # neighbouring faces under subdivision.
    for i in range(4):
        move = candidates.copy()
        move[a[candidates[b]]] = True
        move[b[candidates[a]]] = True
        candidates = move
    L = d.T @ d
    sub = d[:, candidates]
    lap = L[:, candidates]
    stencil = 0.023 * (sub.T @ sub) + 0.012 * (lap.T @ lap)
    length2 = float(np.median(h2[candidates]))
    anchor = 0.006 + 0.018 * np.minimum(5, h2[candidates] / length2)
    reg = (stencil + sparse.diags(anchor)) / length2
    mats = []
    weights = []
    normals = []
    for j, n, area in terms:
        take = candidates[t].any(1)
        mats.append(j[take.repeat(2)])
        weights.append(0.5 * np.clip(area[take] / length2, 0.07, 6.0))
        normals.append(n[take])
    j = sparse.vstack(mats, format="csr")
    normal = np.concatenate(normals)
    w = np.concatenate(weights)
    before = j @ v
    local = j[:, candidates]
    diag = reg.diagonal() + local.power(2).T @ w.repeat(2)
    constraints = []
    for coef, axis, separation in planes:
        subset = coef[:, candidates]
        scale = 6.0 / length2
        diff = dot(coef @ v, axis) - separation
        constraints.append((subset, axis, diff, scale))
    pitch = 1.0 / np.sqrt(diag[:, None])

    def loss(x):
        diff = x.reshape(-1, 3) * pitch
        value, grad = penalty(before + local @ diff, w, normal, floor, ceiling)
        g = reg @ diff
        value += 0.5 * (diff * g).sum()
        g += local.T @ grad
        for coef, axis, offset, scale in constraints:
            violation = np.minimum(dot(coef @ diff, axis) + offset, 0.0)
            value += 0.5 * scale * (violation @ violation)
            g += coef.T @ ((scale * violation)[:, None] * axis)
        return float(value), (g * pitch).ravel()

    result = minimize(
        loss,
        np.zeros((int(candidates.sum()) * 3,)),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=steps, ftol=1.0e-12, gtol=1.0e-8, maxcor=14),
    )
    out = v.copy()
    out[candidates] += result.x.reshape(-1, 3) * pitch
    if not np.isfinite(out).all():
        raise ValueError("Non-finite correction")
    return out, dict(
        active=int(candidates.sum()), steps=result.nit, cost=round(float(result.fun), 7)
    )


def repair(v, q, reference, fallback=None):
    f = triangles(q)
    base, base_log = relax(reference, q, limit=2)
    L = limit_operator(q, len(v))
    # In some frames the template morphs already overlap at rest. Recover
    # their local separation from the unmorphed harness in the same stance.
    if base_log[-1] or len(crossings(L @ base, f)):
        if fallback is None:
            raise ValueError("A nonintersecting template is required")
        frame, calibration = relax(fallback(), q, limit=3)
        origin = base.copy()
        for step in range(4):
            base, diag = preserve(base, q, origin, companion=frame)
            base_log.append(len(crossings(base, f)))
            if not base_log[-1] and not len(crossings(L @ base, f)):
                break
        else:
            raise ValueError("No clean material reference")
    before = inspect(v, q, base)
    current, initial = relax(v, q, limit=2)
    solve = []
    contacts = []
    L = limit_operator(q, len(v))
    for iteration in range(4):
        current, diag = preserve(current, q, base)
        solve.append(diag)
        contacts.append(
            [len(crossings(op, triangles(q))) for op in [current, L @ current]]
        )
        if not any(contacts[-1]):
            if not any(
                inspect(z, q, r)["reversed"]
                for z, r in [(current, base), (L @ current, L @ base)]
            ):
                break
    result = dict(
        before=before,
        reference=base_log,
        initial=initial,
        solve=solve,
        contacts=contacts,
        after=inspect(current, q, base),
        limit=inspect(L @ current, q, L @ base),
        change_mm=np.round(
            np.percentile(
                1000 * np.linalg.norm(v - current, axis=1), [50, 95, 99, 100]
            ),
            5,
        ).tolist(),
    )
    return current, result


def fitted(fit, x, q):
    original = unpinch(fit.stance(x))
    neutral = x.copy()
    neutral[: fit.space.n] = 0.0

    def fallback():
        from harness.open_pose import OpenPose

        return OpenPose(
            fit.space,
            neutral[None, : fit.space.n],
            x[None, fit.space.n : fit.k],
            frame=False,
        ).vertices()[0]

    return repair(original, q, unpinch(fit.stance(neutral)), fallback)


def layered(v, q, reference, offsets=(), rounds=4):
    """Repair the common base of additive surface layers.

    Check both the bare surface and each proposed offset at cage and limit.
    The neutral edit is shared, so the sculpt layers remain independently
    removable. Offsets are probes, not baked displacements. The caller must
    still evaluate the final nonlinear layers on the subdivided surface.
    """
    proposals = (np.zeros_like(v), *offsets)
    if any(d.shape != v.shape or not np.isfinite(d).all() for d in proposals):
        raise ValueError("Check detail vectors")
    if rounds < 1:
        raise ValueError("Expected at least one pass")
    f = triangles(q)
    L = limit_operator(q, len(v))

    def count(x):
        return [len(crossings(x, f)), len(crossings(L @ x, f))]

    if any(count(reference)):
        raise ValueError("Expected a clear reference")
    out = v.copy()
    trace = []
    for _ in range(rounds):
        start = out.copy()
        for d in proposals:
            state = out + d
            corrected, report = preserve(state, q, reference)
            out += corrected - state
            trace.append(report["active"])
        pairs = [count(out + d) for d in proposals]
        if not np.any(pairs):
            break
        if np.array_equal(start, out):
            break
    if np.any(pairs):
        raise ValueError(f"Unresolved detail contacts {pairs}")
    return out, dict(
        active=trace,
        pairs=pairs,
        max_mm=float(np.linalg.norm(out - v, axis=1).max() * 1000),
    )
