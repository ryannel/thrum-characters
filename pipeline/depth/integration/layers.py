"""Integrate measured slopes on the visible sides of a depth discontinuity.

Each projected face contributes the component of its unnormalised normal
perpendicular to the observed direction. Unlike a cosine penalty this has a
useful derivative even on an accidental near-vertical wall. Do not send a
normal, a derivative or a continuity equation across an occluded strip.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from . import projective, turns


def bounded_system(matrix, rhs, lower, upper):
    """Minimise x'Ax/2 - b'x with optional box constraints on inverse depth."""
    n = len(rhs)
    if (rhs.shape!=(n,) or lower.shape!=(n,) or upper.shape!=(n,) or matrix.shape!=(n,n)
            or np.any(lower>=upper) or not np.isfinite(rhs).all()
            or np.isnan(lower).any() or np.isnan(upper).any()):
        raise ValueError("Check inverse-depth bounds and dimensions")
    x = np.zeros_like(rhs,dtype=float)
    fixed = np.zeros(n,np.int8)
    for _ in range(60):
        free = fixed==0
        if free.any():
            b = rhs[free]-matrix[free][:,~free]@x[~free]
            x[free] = spsolve(matrix[free][:,free],b,permc_spec="MMD_AT_PLUS_A")
        if not np.isfinite(x).all():
            raise ValueError("Singular visible plane system")
        # A lower bound is active if its derivative is nonnegative. At an
        # upper bound the sign reverses. Release stale constraints together.
        release = (matrix@x-rhs)*fixed>1.e-8
        low,high = free&(x<lower),free&(x>upper)
        if not (release|low|high).any():
            return x
        x[low],x[high] = lower[low],upper[high]
        fixed[release],fixed[low],fixed[high] = 0,-1,1
    raise ValueError("Could not reconcile the bounds")


def project(camera, chart, faces, target, distance, face_distance, measured, first,
            *, inner=4., reach=6., screen=.001, limit=None):
    """Fit the visible triangles. Keep every ray and every vertex outside reach."""
    n = len(chart)
    if (chart.shape!=(n,3) or faces.ndim!=2 or faces.shape[1]!=3 or
            target.shape!=faces.shape or face_distance.shape!=(len(faces),) or
            distance.shape!=(n,) or measured.shape!=(n,) or measured.dtype!=bool or
            first.shape!=(n,) or not 0.<inner<reach or not 0.<screen<np.inf or
            not np.isfinite(chart).all() or not np.isfinite(first[measured]).all()
            or not np.isfinite(distance).all() or not np.isfinite(face_distance).all()
            or min(distance.min(),face_distance.min())<0. or
            not np.allclose(np.linalg.norm(target,axis=1),1.,atol=.00001)):
        raise ValueError("Check the two visible banks")
    ids = np.flatnonzero(distance<reach)
    if not len(ids) or not np.isin(ids,faces).all():
        raise ValueError("Unconstrained point at a depth step")
    xy,z = chart[:,:2],chart[:,2]
    base = projective.coordinates(camera,z)
    planes,area = projective.coefficients(xy,faces,camera)
    old = projective.normals(planes,base[faces])[0]
    ratio = turns.ramp(face_distance,inner,reach)
    desired = target+(old-target)*ratio[:,None]
    lengths = np.linalg.norm(desired,axis=1)
    if lengths.min()<.1:
        raise ValueError("Opposed rays in the transition")
    desired /= lengths[:,None]

    # On a projected triangle the plane vector is M w + (0,0,1).
    # Starting at the current w, solve for its increment only.
    projection = np.eye(3)-desired[:,:,None]*desired[:,None,:]
    rows = projection@planes
    delta = -(np.einsum("ijk,ik->ij",rows,base[faces])+projection[:,:,2])
    lap = (rows.transpose(0,2,1)@rows)*area[:,None,None]
    rhs = np.einsum("ikj,ik->ij",rows,delta)*area[:,None]
    i = np.broadcast_to(faces[:,:,None],lap.shape).ravel()
    j = np.broadcast_to(faces[:,None,:],lap.shape).ravel()
    terms = np.bincount(faces.ravel(),weights=rhs.ravel(),minlength=n)
    weight = screen*np.where(measured,1.,.01)+3.*turns.ramp(distance,inner,reach)**2
    system = sparse.csr_matrix((lap.ravel(),(i,j)),shape=(n,n))+sparse.diags(weight)
    lo,hi = np.full(n,-np.inf),np.full(n,np.inf)
    if limit is not None:
        if not 0.<limit<np.inf:
            raise ValueError("Check the depth limit")
        for bound,sign in ((lo,-1),(hi,1)):
            bound[measured] = projective.coordinates(camera,first[measured]+sign*limit)-base[measured]
    w = base[ids]+bounded_system(system[ids][:,ids],terms[ids],lo[ids],hi[ids])
    divisor = camera.scale+camera.inverse_distance*w
    if not (divisor>0.).all():
        raise ValueError("Camera crossed the surface")
    return ids,w/divisor
