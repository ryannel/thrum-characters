"""Fit one depth chart to both triangles of each visible cell.

All distances in the optimisation are in units of pixel pitch. The camera
looks along negative Z with image rows going down. This is the diagonal of
depth.relief.mesh. Neither the rasterizer tie order nor a shading normal
decides which face enters the energy.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .screened import integrate


def direction(gx, gy, axes, *, full=True, knee=.002, gain=18., regularisation=.04, grazing=0.):
    """Return potential and, optionally, gradient and positive GN curvature.

    axes are the target in the two signed slope coordinates and towards
    the camera. e = 1 - n·target is half the squared chord on the sphere.
    The penalty's derivative rises from 1 to 1 + gain, with half the rise
    at e=knee (~3.6 degrees). Unlike a slope residual it remains finite at
    grazing angles. A small slope term prevents runaway vertical walls.
    """
    tx, ty, tz = axes
    inv = 1 / np.sqrt(1 + gx*gx + gy*gy)
    u, v = gx*inv, gy*inv
    dot = tx*u + ty*v + tz*inv
    e = 1 - dot
    a = e/knee
    weight = 1 + gain*a*a/(1 + a*a)
    r = regularisation*tz**2 + grazing*(1-tz)**2
    ex, ey = gx - tx/np.maximum(tz, .1), gy - ty/np.maximum(tz, .1)
    value = e + gain*(e - knee*np.arctan(a)) + .5*r*(ex*ex + ey*ey)
    if not full:
        return value
    p, q = (u*dot - tx)*inv, (v*dot - ty)*inv
    base = weight*inv**2
    extra = (2*gain/knee)*a/(1 + a*a)**2
    return (value, weight*p + r*ex, weight*q + r*ey,
            base*(1 - u*u) + r + extra*p*p, base*(1 - v*v) + r + extra*q*q,
            -base*u*v + extra*p*q)


def cells(domain):
    """Both faces of each full quad, indexed as right angle, X leg, Y leg."""
    grid = np.full(domain.shape, -1, np.int32)
    ids = np.arange(domain.sum(), dtype=np.int32)
    grid[domain] = ids
    a, b, c, d = grid[:-1,:-1], grid[1:,:-1], grid[1:,1:], grid[:-1,1:]
    inside = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    a, b, c, d = (x[inside] for x in (a,b,c,d))
    return ids, np.r_[b,d], np.r_[c,a], np.r_[a,c]


def excess(delta, allowance, unit):
    """Fourth-power distance outside a depth interval and two derivatives."""
    over = np.maximum(0.,np.abs(delta)-allowance)
    r = (over/unit)**2
    return .25*r*over**2, r*over*np.sign(delta), 3.*r


def fit(z, n, domain, measured, scale, *, length=.005, passes=6, original=None, gain=18.):
    """Return signed heights and a monotone solve trace.

    z and n include provisional support in the foreground fringe. No new
    support is admitted to measured. The linear screen is just a starting
    point. Its independent edge weights cannot describe coupled slopes.
    An optional original depth constrains large departures from an individual
    reading without forcing the surface through its small oscillations.
    """
    if (z.ndim != 2 or domain.shape != z.shape or measured.shape != z.shape or
            domain.dtype != bool or measured.dtype != bool or np.any(measured & ~domain) or
            not measured.any() or n.shape != z.shape+(3,) or not isinstance(passes, int) or
            passes < 1 or not np.isfinite([length,scale,gain]).all() or gain<0 or min(length,scale) <= 0):
        raise ValueError("Check foreground, range support, directions and pixel pitch")
    if original is not None and (original.shape!=z.shape or not np.isfinite(original[measured]).all()):
        raise ValueError("Check original range on measured rays")
    initial = integrate(z, n, domain, scale, .014, step=.05, power=2.,
                        confidence=np.where(measured, 1., .001))
    ids, i, j, k = cells(domain)
    seen = measured[domain]
    x = initial[domain].astype(float)*scale
    target = z[domain].astype(float)*scale
    axes = n[domain].astype(float)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    desired = axes[i] + axes[j] + axes[k]
    desired /= np.linalg.norm(desired, axis=1, keepdims=True)
    # First half goes right/up from the triangle corner, second left/down.
    desired[:len(i)//2,:2] *= -1
    area = .5*np.where(seen[i] & seen[j] & seen[k], 1., .25)
    incidence = axes[:,2]
    guarded = original is not None
    screen = np.where(seen, .1 + .9*(incidence if guarded else np.sqrt(incidence)),
                      .001)/(scale*length)**2
    wall = .25 if guarded else .5
    if guarded:
        single = np.where(seen,original[domain],0.).astype(float)*scale
        guard = 2.5*screen*seen
    rows = np.concatenate([ids,i,i,j,j,k,k])
    cols = np.concatenate([ids,j,k,i,k,i,j])

    def scatter(anchor, a, b, c):
        return (anchor + np.bincount(i,a,len(ids)) + np.bincount(j,b,len(ids))
                + np.bincount(k,c,len(ids)))

    def evaluate(current, full):
        # Robust influence for small range fluctuations. The fourth-power
        # term keeps badly conflicting estimates from drifting centimetres.
        delta = current - target
        s, t = scale*.00125, scale*.005
        root = np.sqrt(1 + (delta/s)**2)
        value = (screen*(s*s*(root-1) + .25*wall*delta**4/(t*t))).sum()
        if guarded:
            cost,gradient,curvature = excess(current-single,scale*.004,t)
            value += (guard*cost).sum()
        terms = direction(current[j]-current[i],current[k]-current[i],desired.T,
                          full=full,gain=gain,grazing=.04 if guarded else 0.)
        if not full:
            return value + (area*terms).sum()
        cost, dx, dy, xx, yy, xy = (area*u for u in terms)
        g = screen*(1/root + wall*(delta/t)**2)
        residual = g*delta
        diag = g + 2*wall*screen*(delta/t)**2
        if guarded:
            residual += guard*gradient
            diag += guard*curvature
        rhs = scatter(residual, -dx-dy, dx, dy)
        diagonal = scatter(diag, xx+yy+2*xy, xx, yy)
        values = np.concatenate([diagonal,-xx-xy,-yy-xy,-xx-xy,xy,-yy-xy,xy])
        hessian = sparse.coo_matrix((values, (rows, cols)), shape=(len(ids),)*2).tocsr()
        return value + cost.sum(), rhs, hessian

    trace = []
    for _ in range(passes):
        value, rhs, matrix = evaluate(x, True)
        if not trace:
            trace.append(float(value))
        if np.max(np.abs(rhs)) < 1.e-10:
            break
        step = spsolve(matrix, rhs, permc_spec="MMD_AT_PLUS_A")
        del matrix
        if not np.isfinite(step).all():
            raise ValueError("Non-finite angular update")
        for power in range(12):
            trial = x - step*(.5**power)
            after = evaluate(trial, False)
            if after < value:
                break
        else:
            break
        trace.append(float(after))
        x = trial
        if value - after < 1.e-7*value:
            break
    out = np.zeros_like(z, dtype="f")
    out[domain] = x/scale
    return out, trace
