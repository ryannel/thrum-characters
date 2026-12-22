"""Extend a solved height chart into its unmeasured contour with fixed support.

Only neighbours on the projected surface share slopes. The diagonal edges
preserve the same eight-connected tips as the first stamp. No background
vertex, inferred height or extrapolated normal becomes a measurement.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.ndimage import label


def incident(domain, free):
    """Directed axial and diagonal pairs with at least one free end."""
    y,x = np.nonzero(free)
    h,w = domain.shape
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        for sign in (-1,1):
            b,a = y+sign*dy,x+sign*dx
            valid = np.flatnonzero((a>=0)&(b>=0)&(a<w)&(b<h))
            i,j = (y[valid],x[valid]),(b[valid],a[valid])
            keep = domain[j] if sign>0 else domain[j]&~free[j]
            i,j = tuple(k[keep] for k in i),tuple(k[keep] for k in j)
            if len(i[0]):
                yield i,j,sign*dx,sign*dy


def extend(z, n, domain, measured, scale, *, reach=5.):
    """Continue surface directions and integrate only the unsupported strip.

    First extend the two slopes by a screened harmonic solve with Dirichlet
    boundary values. The slope decays over a few grid spacings in a region
    without data. Then integrate those slopes with measured heights fixed.
    The input z outside measured can be arbitrary, including NaN.
    """
    if (domain.dtype!=bool or measured.dtype!=bool or domain.shape!=z.shape or
            measured.shape!=z.shape or z.ndim!=2 or n.shape!=z.shape+(3,) or
            z.dtype.kind!="f" or not measured.any() or np.any(measured&~domain) or
            not np.isfinite(z[measured]).all() or not np.isfinite(n[measured]).all() or
            (n[measured,2]<=0).any() or not np.isfinite([scale,reach]).all() or min(scale,reach)<=0):
        raise ValueError("Check front heights, directions and mask")
    out = z.copy()
    free = domain & ~measured
    if not free.any():
        return out
    labels,count = label(domain,np.ones((3,3),bool))
    if (np.bincount(labels[measured],minlength=count+1)[1:]==0).any():
        raise ValueError("Disconnected region has no height anchor")

    # Each directed pair starts on an unknown. Assemble the sparse equations
    # once for both the extension and the subsequent integration.
    ids = np.full(z.shape,-1,dtype=np.int32)
    ids[free] = np.arange(free.sum())
    pairs = list(incident(domain,free))
    a,b = [np.concatenate([ids[p[k]] for p in pairs]) for k in (0,1)]
    vec = np.concatenate([np.tile([dx,dy],(len(i[0]),1)) for i,_,dx,dy in pairs])
    weight = 1./np.sum(vec**2,axis=1)
    locked = b<0
    size = int(free.sum())
    ii = np.r_[a,b[~locked]]
    jj = np.r_[b,a[~locked]]
    w = np.r_[weight,weight[~locked]]
    diagonal = np.bincount(ii,w,minlength=size)
    active = jj>=0
    laplace = sparse.diags(diagonal)-sparse.coo_matrix(
        (w[active],(ii[active],jj[active])),shape=(size,size)).tocsr()
    ij = tuple(np.concatenate([j[k] for _,j,_,_ in pairs])[locked] for k in (0,1))
    axes = n[ij].astype(float)
    slope = axes[:,:2]*[-1,1]/np.maximum(.16,axes[:,2:])
    rhs = np.zeros((size,2))
    np.add.at(rhs,a[locked],weight[locked,None]*slope)
    predicted = spsolve(laplace+sparse.eye(size)*(1./reach**2),rhs)
    other = predicted[b]
    other[locked] = slope
    difference = .5*np.einsum("ij,ij->i",predicted[a]+other,vec)/scale
    target = np.bincount(a[locked],weight[locked]*z[ij],minlength=size)
    target += np.bincount(b[~locked],(weight*difference)[~locked],minlength=size)
    target -= np.bincount(a,weight*difference,minlength=size)
    out[free] = spsolve(laplace,target)
    if not np.isfinite(out[free]).all():
        raise ValueError("Unbounded fringe")
    return out
