"""One deformation from a joint linearisation of the visible images.

Every camera supplies signed changes of its image coordinates, its depth,
and the surface orientation. In particular movement under perspective
changes where a normal lands *and* deforms the material carrying it.
Working in physical units gives the same equations after rescaling.
"""

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, LinearOperator
from base import unit, ramp
from depth.shell.screen import differential, lowpass
from depth.shell.outline import constraints
from depth.shell.occluding import outline, match_outline
from depth.shell.surface import normals
from depth.shell.match import raster_normals
from depth.shell.normal_fit import scalar


def stencil(p):
    """Quadratic B splines and analytical derivatives in units of one knot."""
    cell = np.floor(p + 0.5).astype("i")
    x = p - cell
    u = np.stack(
        [0.5 * (0.5 - x) ** 2, 0.75 - x * x, 0.5 * (0.5 + x) ** 2], axis=2
    ).astype("f")
    du = np.stack([x - 0.5, -2 * x, x + 0.5], axis=2).astype("f")
    offsets = np.mgrid[-1:2, -1:2, -1:2].reshape(3, -1).T
    i, j, k = (offsets + 1).T
    a, b, c = u[:, 0, i], u[:, 1, j], u[:, 2, k]
    return (
        cell,
        offsets,
        (a * b * c, du[:, 0, i] * b * c, a * du[:, 1, j] * c, a * b * du[:, 2, k]),
    )


def coordinates(p):
    cell, off, terms = stencil(p)
    low = cell.min(0) - 2
    dims = cell.max(0) - low + 3
    stride = np.array([dims[1] * dims[2], dims[2], 1])
    index = ((cell - low) @ stride)[:, None] + (off @ stride)[None, :]
    codes, idx = np.unique(index, return_inverse=True)
    A = [
        sparse.csr_matrix(
            (
                arr.ravel(),
                np.int32(idx.ravel()),
                np.arange(0, arr.size + 1, 27, dtype="i"),
            ),
            shape=(len(p), len(codes)),
        )
        for arr in terms
    ]
    i = np.arange(len(codes))
    pairs = []
    for dx in stride:
        j = np.searchsorted(codes, codes + dx)
        ok = (j < len(codes)) & (codes[np.minimum(j, len(codes) - 1)] == codes + dx)
        pairs.append((i[ok], j[ok]))
    a, b = map(np.concatenate, zip(*pairs))
    adj = sparse.csr_matrix((np.ones(len(a), "f"), (a, b)), shape=(len(codes),) * 2)
    adj = adj + adj.T
    lap = sparse.diags(np.asarray(adj.sum(1)).ravel(), format="csr") - adj

    def apply(x, v):
        vec = np.zeros((len(v), x.shape[1]), dtype=np.result_type(x, v))
        for start in range(0, len(v), 30000):
            sl = slice(start, start + 30000)
            pos, off, q = stencil(v[sl])
            keys = ((pos - low) @ stride)[:, None] + (off @ stride)[None, :]
            ids = np.minimum(np.searchsorted(codes, keys), len(codes) - 1)
            # Never let a cell beyond one boundary alias a node on the
            # next row. This is possible on hidden parts of a partial scan.
            valid = codes[ids] == keys
            for j in range(3):
                u = pos[:, j, None] - low[j] + off[None, :, j]
                valid &= (u >= 0) & (u < dims[j])
            w = q[0] * valid
            vec[sl] = np.einsum("ij,ijk->ik", w, x[ids])
        return vec

    return A, lap, apply


def correspondence(
    actual,
    reference,
    seen,
    domain,
    p,
    size,
    *,
    window=0.151,
    reach=0.17,
    cycle=0.037,
    band=0.021,
    feather=0.012,
    levels=3,
):
    """Match normal structures in both directions. The measurement grids stay fixed."""
    if len(p) == 0:
        return np.zeros_like(p), np.zeros(0)

    def image(field, mask):
        q = np.float32(mask)
        # Keep foreground/background transitions in the descriptor but
        # soften a change at the silhouette over a real sampling footprint.
        q = cv2.GaussianBlur(q, (0, 0), max(0.66, feather * size))
        mid = lowpass(field, mask, max(0.68, band * size))
        a = np.clip(mid * q[:, :, None], -1.0, 1.0)
        return np.uint8(np.rint(127.0 + a * 120.0))

    a = image(actual, seen)
    b = image(reference, domain)
    w = 2 * max(3, round(window * size)) + 1
    options = dict(
        winSize=(w, w),
        maxLevel=levels,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, 0.035),
        minEigThreshold=0.00015,
    )
    p = np.ascontiguousarray(p, dtype="f")
    loc, ok, err = cv2.calcOpticalFlowPyrLK(a, b, p, None, **options)
    loc = np.where(ok.astype(bool), loc, p)
    back, valid, err2 = cv2.calcOpticalFlowPyrLK(b, a, loc, None, **options)
    good = (ok & valid).ravel().astype(bool)
    gap = np.where(good[:, None], loc - p, 0.0)
    distance = np.linalg.norm(gap, axis=1) / size
    reverse = np.linalg.norm(np.where(good[:, None], back - p, 0.0), axis=1) / size
    disagreement = np.maximum(err, err2).ravel()
    weight = ramp(cycle, 0.2 * cycle, reverse) * ramp(reach, reach * 0.5, distance)
    return gap, np.where(good, weight / np.hypot(1.0, disagreement / 14.0), 0.0)


def image_terms(
    v,
    t,
    n,
    e,
    span,
    h,
    *,
    pitch,
    step,
    blur,
    depth,
    rim,
    clamp,
    slope,
    robust,
    margin,
    angle,
    match,
    occlusion,
    track,
    settings,
    contacts,
    constraints_config,
    lines,
    appearance,
):
    c, m, sdf, z, target, valid, ratio = constraints(e, pitch * span)
    actual, seen, d = raster_normals(c, m.shape[::-1], v, t, n, exterior_only=True)
    common = seen & m & (valid > 0.55)
    size = span * c.scale
    rad = max(0.74, blur * size)
    stride = max(1, int(round(step * size)))
    start = stride // 2
    y, x = np.array(np.where(common[start::stride, start::stride])) * stride + start
    ij = y, x
    q = np.stack([x, y, d[ij]], 1)
    p = c.unproject(q)
    u, w, ray = differential(c, q)
    area = stride**2 / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1.0e-7)
    a = lowpass(actual, common, rad)
    b = lowpass(target, common, rad)
    cur = a[ij]
    obs = b[ij]
    err = cur - obs
    normal = unit(cur) @ np.float32(c.R)
    axis = unit(ray)
    incidence = np.minimum(
        scalar(normal, axis), scalar(unit(obs) @ np.float32(c.R), axis)
    )
    # Confidence of orientation, independent of resolution. Near an
    # internal occlusion we can still observe projected motion.
    face = ramp(-0.04, 0.55, incidence)
    reliable = (0.21 + 0.79 * face) * ramp(0.0, margin, sdf[ij] / size)
    dz = (z[ij] - d[ij]) / h
    sigma = clamp * span / h
    quality = 1.0 / np.sqrt(1.0 + ((dz / sigma) ** 2) * 0.34)
    mass = quality * area * reliable / h**2
    grad = (1.0 - match) * a + match * b

    # Jacobian in world coordinates of the rendered and measured directions.
    def derivatives(field):
        return [cv2.Sobel(field, cv2.CV_32F, i, 1 - i, scale=0.125)[ij] for i in (1, 0)]

    du, dv = derivatives(grad)
    rot = np.float32(c.R)
    tr = h * (
        (du @ rot)[:, :, None] * u[:, None, :] + (dv @ rot)[:, :, None] * w[:, None, :]
    )
    # d(normal) = -(I - n n') D(displacement)' n. The displaced normal
    # must also follow the change in projected position.
    turn = np.eye(3, dtype="f") - normal[:, :, None] * normal[:, None, :]
    turn *= (slope * np.linalg.norm(cur, axis=1) * (0.22 + 0.78 * face))[:, None, None]
    rn = err @ rot
    wt = mass / np.sqrt(1.0 + scalar(rn, rn) / robust**2)
    wt *= angle
    # Depth derivative at a fixed ray, incl. apparent motion of layer edges.
    if depth:
        dn = cv2.GaussianBlur(np.float32(common), (0, 0), rad)
        smooth = cv2.GaussianBlur(
            np.where(common, d, 0.0).astype("f"), (0, 0), rad
        ) / np.maximum(dn, 1.0e-6)
        dx, dy = derivatives(smooth)
        grad_z = c.R[2] - dx[:, None] * u - dy[:, None] * w
        risk = np.maximum(1.0, np.linalg.norm(grad_z, axis=1))
        depth_w = depth * mass / np.hypot(1.0, dz / sigma) / risk ** (2.0 - occlusion)
    else:
        grad_z = np.zeros_like(normal)
        depth_w = np.zeros(len(p))
    result = (p, normal, tr, turn, rn, wt, grad_z, sigma * np.tanh(dz / sigma), depth_w)
    borders = []
    if track and len(p):
        shift, validity = correspondence(
            actual, target, seen, m & (valid > 0.55), q[:, :2], size, **settings
        )
        move = shift / (h * c.scale)
        # Each component constrains one image axis, even at grazing incidence.
        # Combine both directions in the same 3D solve as the range and outline.
        strength = validity * area / h**2 * track
        active = strength > 1.0e-6
        for j, axis in enumerate((u, w)):
            borders.append(
                (p[active], axis[active] / c.scale, move[active, j], strength[active])
            )
    if lines:
        from turn_fit import measurements

        for pp, direction, gap, magnitude in measurements(
            actual, target, seen, m & (valid > 0.60), d, z, c, span, **appearance
        ):
            borders.append((pp, direction, gap / h, magnitude * lines / h))
    if contacts:
        # Keep a discontinuity as one boundary. Its apparent motion is
        # measured along the local sensor-plane edge normal. A freshly
        # disoccluded background must not be pulled toward the front layer.
        from layers import detect, pairs

        search = dict(constraints_config)
        params = dict(
            scale=search.pop("scale", 0.016),
            drop=search.pop("drop", 0.117),
            sharp=search.pop("sharp", 0.47),
            margin=search.pop("margin", 0.13),
        )
        opts = dict(angle=0.052, reach=0.14, limit=clamp, radius=0.075, thickness=0.138)
        opts.update(search)
        model = detect(d, seen, c, span, **params)
        observed = detect(z, (valid > 0.60) & m, c, span, **params)
        for pp, direction, gap, magnitude in pairs(model, observed, c, span, **opts):
            borders.append((pp, direction, gap / h, magnitude * contacts / h))
    if not rim:
        return result, borders
    outline_fit = match_outline(
        outline(seen, d, c.scale),
        outline(m, z, c.scale),
        c,
        span,
        reach=0.155,
        orientation=0.061,
        limit=clamp,
    )
    if not outline_fit:
        return result, borders
    pp, normal, gap, magnitude = outline_fit
    borders.append((pp, normal, gap / h, magnitude * rim / h))
    return result, borders


def solve(
    v, packets, borders, h, *, hold, tension, bending, iterations, precision, eye=None
):
    """Optionally eliminate the two measured front coordinates exactly.

    The derivative of one perspective depth ray with respect to its world
    point is an isotropic scaling. The unit-normal derivative removes it,
    leaving one scalar unknown at each knot even for perspective cameras.
    """
    data = [
        np.ascontiguousarray(np.concatenate(arr), dtype="f") for arr in zip(*packets)
    ]
    p, n, T, S, res, w, L, z, wl = data
    cut = len(p)
    if borders:
        a, b, c, d = (np.float32(np.concatenate(x)) for x in zip(*borders))
        p = np.concatenate([p, a])
        L = np.concatenate([L, b])
        z = np.concatenate([z, c])
        wl = np.concatenate([wl, d])
    if eye is not None:
        from transverse import rays

        axis = (
            np.broadcast_to(np.float32(eye), p.shape)
            if isinstance(eye, np.ndarray)
            else np.float32(rays(eye, np.float64(p)))
        )
        T = np.einsum("ijk,ik->ij", T, axis[:cut])[:, :, None]
        L = scalar(L, axis)[:, None]
        n = scalar(n, axis[:cut])[:, None]
    dim = n.shape[-1]
    basis, lap, apply = coordinates(p / h)
    m = basis[0].shape[1]
    B = basis[0]
    D = sparse.vstack([x[:cut] for x in basis[1:]], format="csr")

    def adjoint(field, value):
        temp = (value * wl)[:, None] * L
        temp[:cut] += np.einsum("ijk,ij->ik", T, field)
        u = np.einsum("ijk,ij->ki", S, field)
        return B.T @ temp + D.T @ (u[:, :, None] * n).reshape(-1, dim)

    rhs = adjoint(w[:, None] * res, z)

    def forward(x):
        val = B @ x
        derivative = (D @ x).reshape(3, cut, dim)
        psi = np.einsum("ijk,jk->ji", derivative, n)
        normal = np.einsum("ijk,ik->ij", T, val[:cut]) + np.einsum("ijk,ik->ij", S, psi)
        return normal, scalar(val, L)

    def matvec(v):
        x = v.reshape(-1, dim)
        dx, dz = forward(x)
        elastic = lap @ x
        return (
            adjoint(w[:, None] * dx, dz)
            + hold * x
            + tension * elastic
            + bending * (lap @ elastic)
        ).ravel()

    diag = lap.diagonal()
    # Scalar diagonal per control point preserves rotation equivariance.
    prior = hold + tension * diag + bending * (diag**2 + diag)
    mass = wl * scalar(L, L)
    mass[:cut] += np.einsum("ijk,ijk->i", T, T) * w
    mass = B.power(2).T @ mass + D.power(2).T @ np.tile(w, 3)
    inverse = np.repeat(1.0 / (prior + mass / dim), dim)

    def op(fn):
        return LinearOperator((dim * m, dim * m), matvec=fn, dtype="f")

    first = np.linalg.norm(rhs)
    val, info = cg(
        op(matvec),
        rhs.ravel(),
        M=op(lambda x: x * inverse),
        rtol=precision,
        maxiter=iterations,
    )
    if info < 0 or not np.isfinite(val).all():
        raise ValueError("Invalid bundle gradient")
    rel = np.linalg.norm(matvec(val) - rhs.ravel()) / max(first, 1.0e-10)
    if eye is not None:
        scalar_dx = apply(val.reshape(-1, 1), v / h)[:, 0]
        directions = eye if isinstance(eye, np.ndarray) else rays(eye, np.float64(v))
        movement = scalar_dx[:, None] * directions * h
    else:
        movement = apply(val.reshape(-1, 3), v / h) * h
    return movement, dict(
        samples=cut, outline=len(p) - cut, nodes=int(m), relative=float(rel)
    )


def fit(
    v,
    t,
    images,
    span,
    *,
    spacing=0.099,
    pitch=0.009,
    step=0.051,
    blur=0.047,
    depth=0.044,
    rim=0.18,
    clamp=0.097,
    slope=0.7,
    robust=0.48,
    margin=0.054,
    angle=1.0,
    match=0.28,
    occlusion=0.45,
    track=0.0,
    contacts=0.0,
    lines=0.0,
    appearance=None,
    constraints_config=None,
    lock=False,
    lateral=False,
    carrier=0.0,
    settings=None,
    front=3.0,
    poles=0.24,
    oblique=0.85,
    back=0.68,
    hold=0.023,
    tension=0.048,
    bending=0.007,
    iterations=26,
    precision=0.003,
    gain=1.0,
    limit=0.068,
):
    """Gauss-Newton step for a continuous shared deformation in object space."""
    if min(spacing, pitch, step, blur, clamp, robust, margin, hold, limit, span) <= 0.0:
        raise ValueError("Nonpositive sample scale")
    if min(tension, bending, rim, angle, depth) < 0.0:
        raise ValueError("Invalid stiffness or weight")
    if lateral and lock:
        raise ValueError("Choose only one movement axis")
    n = normals(v, t)
    h = spacing * span
    packets, borders = [], []
    for i, e in enumerate(images):
        look = e.camera.R[2] @ images[0].camera.R.T
        factor = oblique + (1.0 - oblique) * ramp(0.68, 0.95, abs(look[0]))
        if i == 0:
            factor = front
        elif look[2] < -0.88:
            factor = back
        if not e.silhouette:
            factor *= poles
        factor *= e.gain
        if factor <= 0:
            continue
        row, border = image_terms(
            v,
            t,
            n,
            e,
            span,
            h,
            pitch=pitch,
            step=step,
            blur=blur,
            depth=depth * factor,
            rim=rim * factor,
            clamp=clamp,
            slope=slope,
            robust=robust,
            margin=margin,
            angle=angle * factor,
            match=match,
            occlusion=occlusion,
            track=track * factor,
            settings=settings or {},
            contacts=contacts * factor,
            constraints_config=constraints_config or {},
            lines=lines * factor,
            appearance=appearance or {},
        )
        if len(row[0]):
            packets.append(row)
        borders.extend(border)
    if not packets:
        return np.zeros_like(v), dict(samples=0)
    dx, stats = solve(
        v,
        packets,
        borders,
        h,
        hold=hold,
        tension=tension,
        bending=bending,
        iterations=iterations,
        precision=precision,
        eye=images[0].camera if lock else images[0].camera.R[0] if lateral else None,
    )
    if carrier:
        from depth.shell.field_axis import field_axis

        broad = field_axis(v, t, span * carrier)
        dx *= ramp(0.32, 0.86, abs(broad @ images[0].camera.R[0]))[:, None]
    length = np.linalg.norm(dx, axis=1, keepdims=True)
    stats["peak"] = float(length.max())
    return gain * dx / np.hypot(1.0, length / (span * limit)), stats
