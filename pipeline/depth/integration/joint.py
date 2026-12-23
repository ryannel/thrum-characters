"""Fit a smooth displacement to ranges and all incident surface directions.

Only the increment has a spline representation. Keep the existing detailed
triangles, all observations and the open boundaries. Score the actual export
separately. No rendered normal map participates in that measurement.
"""
import ctypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize

from base import ROOT
from native_build import shared_object
from . import broad, pinned, ray_height


@dataclass(frozen=True)
class Options:
    spacing: int = 6
    iterations: int = 512
    stop_degrees: float = 19.
    depth_band_mm: float = .11
    normal_band_degrees: float = .31
    rigidity: float = 58.
    body: float = 1.6
    local: float = 1.
    first: float = .38
    repeat: float = .14
    guard: float = 150.
    local_guard: float = 4500.
    direction: float = .35
    trust: float = .03

    def __post_init__(self):
        if (type(self.spacing) is not int or self.spacing < 2 or
                type(self.iterations) is not int or self.iterations < 1 or
                not 0. < self.stop_degrees < 90. or
                min(self.depth_band_mm, self.normal_band_degrees) <= 0. or
                any(not 0. <= v < np.inf for v in vars(self).values())):
            raise ValueError("Check joint fit parameters")

    def parameters(self, camera):
        band = np.sin(np.deg2rad(5.)) * np.deg2rad(self.normal_band_degrees)
        return np.array([self.depth_band_mm, band, .001*camera.inverse_distance, self.rigidity,
                         self.body, self.local, self.first, self.repeat, self.guard, self.local_guard,
                         self.direction, self.trust], dtype=np.float64)


@lru_cache(maxsize=1)
def _kernel():
    lib = shared_object(Path(__file__).with_suffix(".cpp"), ROOT / ".cache/libjoint.so",
                        ["-std=c++17", "-O3", "-shared", "-fPIC"], stdlib=True)
    fn = ctypes.CDLL(str(lib)).joint_loss
    fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p]*10
    fn.restype = ctypes.c_double
    return fn


def _loss(start, coeff, data, height, dx, dy, params):
    """Check all native buffer lengths even for an isolated gradient test."""
    n = len(data)
    if (not 0 < n < 2**31 or data.shape != (n, 5) or params.shape != (12,) or
            any(a.shape != (n,) for a in (height, dx, dy)) or
            start.dtype != np.int32 or start.shape != (n+1,) or start[0] != 0 or
            coeff.dtype != np.float32 or coeff.shape != (start[-1], 8) or
            np.any(start[1:] <= start[:-1]) or
            any(t.dtype != np.float64 for t in (data, height, dx, dy, params))):
        raise ValueError("Invalid joint buffers")
    buffers = (start, coeff, data, height, dx, dy, params)
    if any(not t.flags.c_contiguous or not t.flags.aligned for t in buffers):
        raise ValueError("Expected contiguous joint buffers")
    gradients = [np.empty(n, dtype=np.float64) for _ in range(3)]
    value = _kernel()(n, *[t.ctypes.data for t in (*buffers, *gradients)])
    if not np.isfinite(value):
        raise ValueError("Non-finite joint objective")
    return value, gradients


def corners(c, owner, planes, measured, local):
    """Linear numerator and quadratic norm of a tilted plane at a corner.

    A change of log-height gradient (x,y) in pitch units takes the current
    plane normal p to p + q*(-x, y, -dot(c,(x,y))) before normalisation.
    Pair each incident plane with the measurement at the corner. Dividing
    by degree keeps subdivision from multiplying the measurement's vote.
    """
    n = len(c)
    if (c.shape != (n, 2) or not n or owner.ndim != 1 or not owner.size or
            owner.dtype.kind not in 'iu' or owner[0] != 0 or owner[-1] != n-1 or
            np.any(owner[1:] < owner[:-1]) or planes.shape != (len(owner), 3) or
            measured.shape != (n, 3) or local.shape != measured.shape or
            not all(np.isfinite(v).all() for v in (planes, measured, local, c))):
        raise ValueError("Invalid corner observations")
    degree = np.bincount(owner, minlength=n)
    valid = np.linalg.norm(local, axis=1) > .75
    if (not degree.all() or any(np.abs(np.linalg.norm(a, axis=1)-1.).max(initial=0.) > 1.e-4
                               for a in (planes, measured, local[valid]))):
        raise ValueError("Expect unit normals at every fitted corner")
    ends = np.cumsum(degree*(1+valid.astype(int)))
    if ends[-1] >= 2**31:
        raise ValueError("Too many corner terms")
    start = np.r_[0, ends].astype(np.int32)
    rows = np.empty((int(ends[-1]), 8), np.float32)
    used = valid[owner]
    pos = np.arange(len(used))+np.cumsum(used)-used

    def write(index, ray, p, m, detail):
        a,b = c[ray].T
        q = p[:, 2] - a*p[:, 0] + b*p[:, 1]
        rows[index, 0] = np.einsum("ij,ij->i", p, m).clip(-1., 1.)
        rows[index, 1] = -q*(m[:, 0]+a*m[:, 2])
        rows[index, 2] = q*(m[:, 1]-b*m[:, 2])
        rows[index, 3] = -q*(p[:, 0]+a*p[:, 2])
        rows[index, 4] = q*(p[:, 1]-b*p[:, 2])
        rows[index, 5] = q*q
        rows[index, 6] = 1./degree[ray]
        rows[index, 7] = detail

    write(pos, owner, planes, measured[owner], 0.)
    write(pos[used]+1, owner[used], planes[used], local[owner[used]], 1.)
    return start, rows


def incidence(faces, count, ids):
    """Return all incident faces grouped by sample, including refined triangles."""
    by_vertex = np.full(count, -1, int)
    by_vertex[ids] = np.arange(len(ids))
    by_corner = by_vertex[faces]
    i,j = np.nonzero(by_corner >= 0)
    owner = by_corner[i,j]
    order = np.argsort(owner, kind="stable")
    return owner[order], i[order]


def envelope(chart, faces, planes, vertex, measured, cap):
    """Make open banks and disputed turns immovable before any fitting."""
    valid = vertex >= 0
    ids = vertex[valid]
    owner, indices = incidence(faces, len(chart), ids)
    dot = np.einsum("ij,ij->i", measured[valid][owner], planes[indices])
    steep = np.unique(faces[indices[dot < np.cos(np.deg2rad(cap))]])
    rim = pinned.boundary(faces, len(chart))
    fixed = np.union1d(steep, rim)
    x,y = np.rint(chart[fixed,:2]).astype(int).T
    h,w = valid.shape
    valid[y.clip(0,h-1), x.clip(0,w-1)] = False
    distance = ndimage.distance_transform_edt(np.pad(valid,1))[1:-1,1:-1]
    # The closest 2 x 2 interpolation footprint stays fixed on a diagonal too.
    a = np.clip((distance-1.8)/7.2, 0., 1.)
    return a*a*(3.-2.*a), fixed

def lattice(fade, step):
    select = fade > 0.
    y,x = np.nonzero(select)
    xy = np.column_stack([x,y])
    phi = broad.lattice(xy, fade.shape, step).multiply(fade[select,None]).tocsr()
    keep = np.asarray(phi.sum(0)).ravel() > .03
    if not keep.any():
        raise ValueError("No active displacement knots")
    phi = phi[:,keep]
    index = np.full(fade.shape, -1, int)
    index[select] = np.arange(len(y))

    def adjacent(dx,dy):
        i = index[y+dy,x+dx]
        return phi[np.maximum(i,0)].multiply((i>=0)[:,None])

    dx = .5*(adjacent(1,0)-adjacent(-1,0))
    dy = .5*(adjacent(0,1)-adjacent(0,-1))
    return xy, keep, phi, dx, dy


def minimize(phi, dx, dy, start, coeff, data, camera, options):
    """The variables are millimetres of log height, evaluated on the old chart."""
    params = options.parameters(camera)
    pitch = .001*camera.scale
    penalty = .015
    diag = lambda a: np.asarray(a.power(2).sum(0)).ravel()
    precondition = np.sqrt(diag(phi)+options.rigidity*(diag(dx)+diag(dy))+1.)

    def cost(alpha):
        x = alpha/precondition
        value,(dr,du,dv) = _loss(start, coeff, data, phi@x, (dx@x)*pitch, (dy@x)*pitch, params)
        gradient = phi.T@dr + pitch*(dx.T@du+dy.T@dv) + penalty*x
        return value+.5*penalty*(x@x), gradient/precondition

    zero = np.zeros(phi.shape[1])
    before = cost(zero)[0]
    best = optimize.minimize(cost, zero, jac=True, method="L-BFGS-B",
                             options=dict(maxiter=options.iterations, ftol=1.e-10))
    if (best.status not in (0,1) or not np.isfinite(best.x).all() or
            not np.isfinite(best.fun) or best.fun>before+1.e-8):
        raise ValueError("Failed to lower the joint loss")
    return best.x/precondition, dict(iterations=int(best.nit), converged=bool(best.success),
                                     improvement=round(float(before-best.fun),6))


def fit(camera, chart, faces, planes, vertex, z, first, repeated, normal, tight,
        *, options=Options()):
    """Move the measured rays and apply the same field on refinement vertices.

    vertex[y,x] must be -1 everywhere except measured, visible body samples.
    tight has one row per such sample. An all-zero row means no local vote.
    Additional vertices have no independent range or direction observation.
    """
    if (z.ndim != 2 or not z.size or vertex.dtype.kind != 'i' or
            any(t.shape != z.shape for t in (first,repeated,vertex)) or
            normal.shape != z.shape+(3,) or not np.isfinite(camera.scale) or camera.scale <= 0. or
            chart.ndim != 2 or chart.shape[1] != 3 or not np.isfinite(chart).all() or
            faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu' or
            not len(faces) or faces.min()<0 or faces.max()>=len(chart) or
            planes.shape != faces.shape or not np.isfinite(planes).all()):
        raise ValueError("Check joint camera chart")
    measured = vertex>=0
    ids = vertex[measured]
    if (not len(ids) or ids.max()>=len(chart) or np.unique(ids).size!=len(ids) or
            tight.shape!=(len(ids),3) or vertex.min() < -1 or
            np.max(abs(chart[ids,:2]-np.column_stack(np.nonzero(measured)[::-1])))>.001 or
            np.max(abs(chart[ids,2]-z[measured]))>1.e-5 or
            not all(np.isfinite(v[measured]).all() for v in (normal,z,first,repeated))):
        raise ValueError("Check measured rays and close directions")
    fade, fixed = envelope(chart, faces, planes, vertex, normal, options.stop_degrees)
    select = fade>0.
    if not select.any():
        raise ValueError("No interior samples")
    xy, keep, phi, dx, dy = lattice(fade, options.spacing)
    c = (xy-camera.center)*camera.inverse_distance/camera.scale
    owner, triangles = incidence(faces, len(chart), vertex[select])
    start, coef = corners(c, owner, planes[triangles], normal[select], tight[select[measured]])
    here = z[select].astype(float)
    inputs = np.column_stack([(first[select]-here)*1000., (repeated[select]-here)*1000.,
                              c, 1.-here*camera.inverse_distance])
    alpha, stats = minimize(phi,dx,dy,start,coef,inputs,camera,options)
    # Continuous rays on the subdivided chart. Explicitly pin even subpixel
    # rim vertices to avoid a one-ULP edit after a project/unproject round trip.
    p = chart[:,:2]
    strength = ndimage.map_coordinates(fade, p.T[::-1], order=1, mode="constant")
    strength[fixed] = 0.
    move = np.flatnonzero(strength>1.e-6)
    delta = (broad.lattice(p[move], z.shape, options.spacing)[:,keep]@alpha)*strength[move]
    previous = ray_height.encode(camera, chart[move,2])
    height = ray_height.decode(camera, previous+.001*delta)
    stats.update(samples=len(xy), observations=len(coef), controls=len(alpha), protected=len(fixed))
    return move, height, stats
