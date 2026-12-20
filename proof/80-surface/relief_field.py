"""Preserve local surface detail where one camera measures it reliably."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from base import unit, ramp
from depth.shell.normal_fit import scalar
from depth.shell.normal_jacobian import assemble
from depth.shell.pixel_fit import accumulate
from depth.shell.field_axis import field_axis
from depth.shell.surface import average, normals
from depth.shell.fairing import smooth, iterations
from depth.shell.strain_fit import project, principal, motion_axis


def project_field(
    x, t, axis, n, target, w, span, *, reach, stretch, vertex, range_delta, clip
):
    K, b, mass = project(
        x, t, axis, n, target, w * (1.0 - vertex), reach * span, stretch
    )
    if vertex > 0.0:
        adj, rhs = assemble(x, t, axis, n, target, w * vertex)
        K = K + adj
        b += rhs
        del adj, rhs
    b += mass * range_delta
    pre = sparse.diags(1.0 / np.maximum(1.0e-10, K.diagonal()), format="csr")
    value, info = cg(K, b, M=pre, rtol=0.0007, maxiter=118)
    if info < 0 or not np.isfinite(value).all():
        raise ValueError("Non-finite update")
    length = clip * span
    return (length * np.tanh(value / length))[:, None] * axis, dict(
        relative=float(np.linalg.norm(K @ value - b) / (1.0e-10 + np.linalg.norm(b))),
        maximum=float(np.max(abs(value))),
    )


def rotate_field(
    x,
    t,
    n,
    target,
    confidence,
    range_delta,
    axis,
    span,
    reach,
    clip,
    *,
    stiffness=0.14,
    turn=1.0,
    width=0.0,
    sweeps=140,
):
    """Integrate one compatible rotation field on a shared graph.

    A measured normal imposes a local rotation, not an independent height
    stamp. Match the rotated incident edges in all three dimensions with a
    screened least-squares solve. Neighbours in shadow move coherently. A
    contradictory pair of rotations cancels in the load rather than making
    two independently displaced surface layers.
    """
    from depth.shell.deform import metrics

    mass, lap = metrics(x / span, t)
    mass = np.float32(mass / (reach * reach))
    lap = lap.astype("f")
    precondition = sparse.diags(
        1.0 / np.maximum(1.0e-12, (1.0 + stiffness) * lap.diagonal() + mass),
        format="csr",
    )
    system = lap * (1.0 + stiffness) + sparse.diags(mass, format="csr")
    # Infinitesimal rotations avoid the tangential compression of averaging
    # finite rotations. The optional nonlinear part uses Rodrigues' formula.
    factor = np.minimum(1.0, confidence * 1.35)
    omega = np.cross(n, target) * factor[:, None]
    cosine = scalar(n, target)
    if not 0 <= width <= 1 or turn <= 0:
        raise ValueError("Invalid rotation control")
    force = np.zeros_like(x)
    edges = sparse.triu(lap, k=1, format="coo")
    for start in range(0, len(edges.data), 90000):
        g = slice(start, start + 90000)
        i, j = edges.row[g], edges.col[g]
        e = x[i] - x[j]
        motion = np.zeros_like(e)
        for k in (i, j):
            spin = omega[k]
            d = np.cross(spin, e)
            if width:
                d += width * np.cross(spin, d) / np.maximum(0.15, 1.0 + cosine[k, None])
            motion += d
        value = -(0.5 * turn) * edges.data[g, None] * motion
        np.add.at(force, i, value)
        np.add.at(force, j, -value)
    force += (mass * range_delta)[:, None] * axis

    def resolve(b):
        sol, code = cg(system, b, M=precondition, rtol=0.0007, maxiter=sweeps)
        if code < 0 or not np.isfinite(sol).all():
            raise ValueError("Invalid rotational solve")
        return sol

    dx = np.stack([resolve(b) for b in force.T], axis=1)
    length = np.linalg.norm(dx, axis=1)
    return dx / np.hypot(1.0, length[:, None] / (clip * span)), dict(
        relative=float(
            np.linalg.norm(system @ dx - force) / max(1.0e-12, np.linalg.norm(force))
        ),
        maximum=float(length.max()),
    )


def compatibility(graph, count, ids, w, delta, *, threshold, steps):
    """Estimate support for detail on the surface, before blending cameras.

    An isolated large tilt can be an unrelated edge in this projection.
    Track local mean *squared* disagreement. Opposing sides of an offset
    fold must not cancel. The graph follows the surface across occlusions.
    Visibility confidence is normalised on the same neighbourhood.
    """
    if threshold <= 0 or steps < 1:
        raise ValueError("Invalid normal compatibility scale")
    moment = np.zeros((count, 2), "f")
    mass = w / (w + 0.02)
    moment[ids, 0] = mass
    moment[ids, 1] = mass * scalar(delta, delta)
    tally = smooth(graph, moment, steps)[ids]
    variance = tally[:, 1] / np.maximum(tally[:, 0], 1.0e-12)
    return 1.0 / (1.0 + (variance / threshold**2) ** 2)


def recover(
    v,
    t,
    images,
    span,
    *,
    pitch=0.0034,
    reach=0.08,
    stretch=0.041,
    vertex=0.93,
    clip=0.012,
    band=0.074,
    tilt=0.67,
    window=0.218,
    power=9.0,
    floor=0.014,
    authority=5.0,
    facing=0.25,
    margin=0.04,
    cardinal=6.0,
    rays=0.82,
    broadside=0.34,
    boost=1.1,
    regularity=0.051,
    range_weight=0.02,
    sharpness=0.0,
    protect=0.55,
    softness=0.26,
    guide_radius=0.039,
    compatible=0.0,
    spread=0.026,
    rotations=None,
    floor_cardinal=0.10,
    association=None,
):
    """Match the visible first hit. Anchor position and tilt at different scales.

    Use a camera ray for fine changes where the surface faces the camera.
    Across a fold, use the local surface direction continuously. Large changes
    in orientation are damped in regions with conflicting evidence. Where a
    sharp return lacks support a normal-field prior provides a smooth target.
    """
    x = np.float32(v)
    g = average(t, len(v))
    n = normals(x, t)
    k = iterations(v, t, span * regularity)
    mean = smooth(g, n, k)
    guide = unit(smooth(g, n, iterations(v, t, span * guide_radius)))
    broad = field_axis(x, t, span * window)
    views = principal(images, cardinal, floor_cardinal) if cardinal else images
    energy = np.zeros((len(x), 7), "f")
    if compatible:
        steps = iterations(v, t, span * spread)
    counts = {}
    if association is None:
        collect = accumulate
    else:
        from material_fit import accumulate as collect
    for i, e in enumerate(views):
        ids, w, delta, dz, count = collect(
            x,
            t,
            e,
            n,
            broad,
            span,
            pitch,
            margin,
            power,
            band=band,
            tilt=tilt,
            facing=facing,
            depth_scale=0.096,
            layers=dict(radius=0.031, spread=0.056),
            **({"association": association} if association is not None else {}),
        )
        counts[e.name] = int(count)
        if not i:
            w *= authority
        if compatible:
            support = compatibility(
                g, len(x), ids, w, delta, threshold=compatible, steps=steps
            )
            # Leave unsupported points in the system as stationary
            # observations. Reducing the weight alone would renormalise
            # the same wrong signal back to full strength.
            energy[ids, 6] += w * support
            delta = delta * support[:, None]
            dz = dz * support
        energy[ids, :3] += delta * w[:, None]
        energy[ids, 3] += w
        energy[ids, 4] += w * dz
        energy[ids, 5] += w * scalar(delta, delta)
    mass = np.maximum(1.0e-12, energy[:, 3])
    direction = energy[:, :3] / mass[:, None]
    if compatible:
        confidence = energy[:, 6] / mass
        direction /= np.maximum(0.65, confidence[:, None])
    conflict = np.maximum(0.0, energy[:, 5] / mass - scalar(direction, direction))
    w = mass / (mass + floor) / np.hypot(1.0, conflict / 0.052)
    if sharpness:
        # Correct the averaging inherent in a piecewise-linear normal
        # interpolant by one residual iteration. It is zero at a match.
        correction = smooth(g, direction, 2)
        direction += sharpness * (direction - correction)
    actual = boost * direction
    target = unit(n + actual)
    turning = 1.0 - np.minimum(1.0, np.linalg.norm(mean, axis=1))
    # Unmatched creases show large local residuals even when neighbouring
    # positive and negative errors cancel. Preserve measured smooth detail.
    discrepancy = energy[:, 5] / mass
    neighbourhood = smooth(g, discrepancy, max(1, k // 5))
    certainty = smooth(g, w, max(1, k // 5))
    unsupported = 1.0 - ramp(0.01, 0.29, certainty) * (
        1.0 - ramp(0.018, 0.096, neighbourhood)
    )
    prior = softness * ramp(0.079, 0.32, turning) * unsupported
    prior *= 1.0 - protect * ramp(0.34, 0.82, broad @ views[0].camera.R[2])
    if softness:
        target = unit(target * w[:, None] + unit(mean) * prior[:, None] + n * 1.0e-9)
    w = np.minimum(1.0, w + prior)
    # Ray authority is determined by the broad carrier, so an individual
    # wrinkle or triangle cannot change camera assignment.
    camera = motion_axis(x, views, broad, authority=authority, power=power)
    alignment = ramp(0.05, 0.52, scalar(guide, camera))
    amount = (
        rays
        * alignment
        * ramp(broadside, 1.0, np.max(abs(broad @ views[0].camera.R.T), axis=1))
    )
    axis = unit(guide + (camera - guide) * amount[:, None])
    shift = range_weight * w * np.clip(energy[:, 4] / mass, -clip * span, clip * span)
    if rotations is not None:
        dx, stats = rotate_field(
            x, t, n, target, w, shift, axis, span, reach, clip, **rotations
        )
        return dx, dict(counts=counts, prior=int((prior > 0.1).sum()), **stats)
    dx, stats = project_field(
        x,
        t,
        axis,
        n,
        target,
        w,
        span,
        reach=reach,
        stretch=stretch,
        vertex=vertex,
        range_delta=shift,
        clip=clip,
    )
    return dx, dict(counts=counts, prior=int((prior > 0.1).sum()), **stats)
