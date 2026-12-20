"""Preserve measured front detail while fitting an independent transverse width."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from base import unit, ramp
from depth.shell.normal_fit import scalar
from depth.shell.normal_jacobian import assemble
from depth.shell.pixel_fit import accumulate
from depth.shell.surface import normals, average
from depth.shell.strain_fit import project
from depth.shell.fairing import smooth, iterations
from transverse import rays


def integrate(
    v,
    t,
    images,
    span,
    *,
    pitch=0.0028,
    margin=0.047,
    power=2.0,
    floor=0.034,
    band=0.102,
    tilt=0.68,
    reach=0.064,
    stretch=0.064,
    vertex=0.86,
    clip=0.008,
    gain=1.07,
    cross=0.02,
    range_weight=0.07,
    strict=True,
    dominance=0.52,
):
    """Solve for one scalar height increment per sample using actual sampled normals."""
    ref = images[0]
    axis = np.float32(rays(ref.camera, v))
    x = np.float32(v)
    n = normals(x, t)
    g = average(t, len(v))
    step = iterations(v, t, 0.046 * span)
    guide = unit(smooth(g, n, step))
    ids, wt, direction, dz, count = accumulate(
        x,
        t,
        ref,
        n,
        guide,
        span,
        pitch,
        margin,
        power,
        band=band,
        tilt=tilt,
        facing=0.35,
        depth_scale=0.096,
        layers=dict(radius=0.03, spread=0.045),
    )
    W = np.zeros(len(v), "f")
    incidence = scalar(n[ids], axis[ids])
    W[ids] = wt / (floor + wt) * ramp(0.13, 0.5, incidence)
    if dominance > 0.0:
        from depth.shell.field_axis import field_axis

        # The carrier of a bump determines the best view, even on a steep flank.
        broad = field_axis(x, t, 0.213 * span)
        merit = broad @ ref.camera.R[2]
        W *= ramp(dominance, min(0.98, dominance + 0.26), merit)
    target = n.copy()
    target[ids] = unit(n[ids] + direction)
    K, b, mass = project(
        x, t, axis, n, target, W * (1.0 - vertex), reach * span, stretch
    )
    if vertex > 0.0:
        adj, rhs = assemble(x, t, axis, n, target, W * vertex)
        K = K + adj
        b += rhs
        del adj, rhs
    # Weighted range prior and clamp when a transverse projection controls
    # the current point. A ray never changes coordinates on the front sensor.
    length = clip * span
    b[ids] += range_weight * mass[ids] * W[ids] * np.clip(dz, -length, length)
    if strict:
        other = smooth(g, np.float32(W), max(1, step // 4))
        K += sparse.diags(
            mass * (1.0 + cross) * (1 - ramp(0.0, 0.08, other)) * 20.0, format="csr"
        )
    pre = sparse.diags(1.0 / np.maximum(1.0e-10, K.diagonal()), format="csr")
    value, info = cg(K, b, M=pre, rtol=0.001, maxiter=104)
    if info < 0 or not np.isfinite(value).all():
        raise ValueError("Unstable projection")
    z = gain * length * np.tanh(value / length)
    return z[:, None] * axis, dict(
        pixels=int(count),
        relative=float(np.linalg.norm(K @ value - b) / (1.0e-10 + np.linalg.norm(b))),
        quantiles=np.percentile(np.abs(z), [80, 95, 99, 100]).tolist(),
    )
