"""Screened normal integration on the observed part of a range image.

Use camera right, up and towards the eye for the directions. One unit of
distance in the linear system is one pixel's width on the subject. Only
neighbours measured on both ends contribute a derivative. Depth sets the
origin independently on every component. No flux crosses the background.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def integrate(z, n, valid, scale, length, *, step=.018, passes=1, slope=.08,
              depth=.001, power=2., exponent=-1.5, confidence=None):
    """Fit actual heights. Never change the comparison field.

    scale in px per model unit. length controls screening, step reduces trust
    across depth jumps. For extra passes, depth and slope set the robust
    residual scales in model units and dimensionless slope respectively.
    confidence is a relative weight on depth, e.g. for a less certain rim.
    """
    if (valid.dtype != bool or valid.shape != z.shape or z.ndim != 2 or
            n.shape != z.shape+(3,) or not valid.any() or
            not np.isfinite([scale,length,step,depth,slope,power,exponent]).all() or
            min(scale,length,step,depth,slope) <= 0 or power < 0 or
            not isinstance(passes,int) or passes < 1):
        raise ValueError("Check screen, pitch, weights and sample domain")
    target = np.asarray(z[valid],float)*scale
    axes = np.asarray(n[valid],float)
    norm = np.linalg.norm(axes,axis=1)
    if (not np.isfinite(target).all() or not np.isfinite(norm).all() or
            (norm < 1e-6).any() or (axes[:,2] <= 0).any()):
        raise ValueError("Only finite range and front-facing directions are supported")
    axes /= norm[:,None]
    index = np.full(valid.shape,-1,np.int32)
    ids = np.arange(len(target),dtype=np.int32)
    index[valid] = ids
    screen = np.full(len(ids),1/(scale*length)**2)
    if confidence is not None:
        if confidence.shape != valid.shape or not np.isfinite(confidence[valid]).all() or np.any(confidence[valid]<=0):
            raise ValueError("Every depth anchor needs a positive confidence")
        screen *= confidence[valid]
    edges = []
    for axis,sign in ((0,-1.),(1,1.)):
        a,b = (index[:,:-1],index[:,1:]) if axis==0 else (index[:-1],index[1:])
        keep = (a>=0)&(b>=0)
        i,j = a[keep],b[keep]
        cos = .5*(axes[i,2]+axes[j,2])
        desired = sign*.5*(axes[i,axis]+axes[j,axis])/np.maximum(cos,.1)
        discrepancy = (target[j]-target[i]-desired)/(scale*step)
        weight = cos**power/(1+discrepancy**6)
        edges.append((i,j,cos,desired,weight))

    # Each edge contributes w (z_j - z_i - desired)^2. In each directional
    # list i and j are individually unique, so indexed addition is safe.
    rows = np.concatenate([ids,*[e[0] for e in edges],*[e[1] for e in edges]])
    cols = np.concatenate([ids,*[e[1] for e in edges],*[e[0] for e in edges]])
    current = target
    for k in range(passes):
        diagonal = screen.copy()
        if k:
            diagonal *= (1+((current-target)/(depth*scale))**2)**(-.6)
        rhs = diagonal*target
        off = []
        for i,j,cos,desired,w in edges:
            if k:
                err = (current[j]-current[i]-desired)*cos/slope
                w = w*(1+err**2)**(.5*exponent)
            diagonal[i] += w
            diagonal[j] += w
            rhs[i] -= w*desired
            rhs[j] += w*desired
            off.append(-w)
        matrix = coo_matrix((np.concatenate([diagonal,*off,*off]),(rows,cols)),
                            shape=(len(ids),len(ids))).tocsr()
        current = spsolve(matrix,rhs,permc_spec="MMD_AT_PLUS_A")
        if not np.isfinite(current).all():
            raise ValueError("Non-finite screened surface")
    out = np.zeros(z.shape,np.float32)
    out[valid] = current/scale
    return out
