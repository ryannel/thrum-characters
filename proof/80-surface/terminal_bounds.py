"""Constrain a registered terminal loop from both near and far sides.

A near-side height can place the back of a cut outside another silhouette.
Resolve that conflict in 3D, without editing the camera or the source. The
outer inequality acts only where the reference is known. Oblique sight lines
carry less vertical weight. The same prior is used at any scale.
"""

from dataclasses import replace
import numpy as np
from scipy.spatial import cKDTree
from depth.shell.cuff import modes
from opening_fit import circle
from terminal_width import fit_contours


def curves(images):
    # Do not constrain the shape at an arbitrary image crop.
    out = []
    for e in images:
        domain = e.domain
        h, w = domain.shape
        xy = []
        for axis in (0, 1):
            y, x = np.nonzero(np.diff(domain, axis=axis))
            if len(x):
                xy.append(np.column_stack([x + 0.5 * axis, y + 0.5 * (1 - axis)]))
        if xy:
            out.append((e.camera, domain, cKDTree(np.concatenate(xy))))
    return out


def penetration(curve, points):
    """Signed distance of outside samples, positive out, zero within."""
    c, domain, tree = curve
    p = c.project(points)[:, :2]
    h, w = domain.shape
    x, y = np.rint(p).astype(int).T
    valid = (0 <= x) & (x < w) & (0 <= y) & (y < h)
    active = valid.copy()
    active[valid] = ~domain[y[valid], x[valid]]
    dist, ix = tree.query(p)
    normal = (p - tree.data[ix]) / np.maximum(1.0e-6, dist[:, None])
    gap = dist * active / c.scale
    return gap, normal, p


def bound(
    cuff,
    images,
    *,
    weight=2.0,
    width=1.0,
    bend=0.11,
    noise=0.1,
    steep=0.15,
    iterations=20,
):
    if (
        weight < 0
        or width <= 0
        or bend < 0
        or noise <= 0
        or not 0 <= steep <= 1
        or iterations < 1
    ):
        raise ValueError("Invalid projected loop settings")
    cams = curves(images)
    if not cams:
        raise ValueError("No visible terminal contours")
    theta = np.arange(360) * np.pi / 180.0
    span = cuff.span
    A = modes(theta, (len(cuff.level) - 1) // 2)
    B = modes(theta, (len(cuff.radial) - 1) // 2)
    k = len(cuff.level)
    l = len(cuff.radial)
    r = circle(theta) * cuff.radii
    dir_r = np.column_stack([r[:, 0] / span, np.zeros(len(theta)), r[:, 1] / span])
    dir_y = np.array([0.0, 1.0, 0.0])
    # Treat a tilted plane as a smooth cut. Penalise only its bending.
    ka = np.repeat(np.arange(k // 2 + 1), 2)[1:]
    kb = np.repeat(np.arange(l // 2 + 1), 2)[1:]
    stiffness = np.diag(
        (bend * np.maximum(0.0, np.r_[ka**2 - 1, kb**2 - 1])) ** 2
    ) * len(theta)
    prior = np.r_[cuff.level / span, cuff.radial]
    support = np.zeros_like(stiffness)
    support[:k, :k] = A.T @ A
    support[k:, k:] = width * B.T @ B
    coeff = prior
    for _ in range(iterations):
        y = np.minimum(A @ coeff[:k], cuff.top / span - 0.045)
        xz = cuff.center + (B @ coeff[k:])[:, None] * r
        points = np.column_stack([xz[:, 0], y * span, xz[:, 1]])
        system = support + stiffness
        target = support @ (prior - coeff) - stiffness @ coeff
        for obs in cams:
            c = obs[0]
            gap, norm, p = penetration(obs, points)
            gap /= span
            if gap.max() == 0.0:
                continue

            def derivative(axis):
                d = c.project(points + 0.001 * span * axis)[:, :2] - p
                return np.sum(d * norm, axis=1) / (0.001 * span * c.scale)

            jac = np.column_stack(
                [A * derivative(dir_y)[:, None], B * derivative(dir_r)[:, None]]
            )
            # Sight lines along the cut axis observe a foreshortened
            # neck. They can provide a bound but not its visible height.
            slope = abs(c.R[2, 1])
            trust = (1.0 - slope * slope) ** 2 * (1.0 - steep) + steep
            mass = weight * trust * (gap > 0.0) / np.hypot(1.0, gap / noise)
            system += jac.T @ (mass[:, None] * jac)
            target -= jac.T @ (mass * gap)
        step = np.linalg.solve(system, target)
        coeff = coeff + 0.6 * step
        if np.max(np.abs(step)) < 1.0e-6:
            break
    if np.min(B @ coeff[k:]) <= 0 or not np.isfinite(coeff).all():
        raise ValueError("Invalid closed attachment")
    return replace(cuff, level=coeff[:k] * span, radial=coeff[k:])


def measured(cuff, images, *, shape=None, **settings):
    return bound(fit_contours(cuff, images, **(shape or {})), images, **settings)
