"""One-sided shape correction for retreating outlines. No anatomy or model units."""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import splu
from depth.retention import operator
from base import normals


def obstacles(origin,proposal,triangles,views,store):
    """Project the original outward normal into each losing image.

    Each vanished source pixel contributes the three vertices of its
    original supporting triangle. Only the image-normal component of
    their displacement is constrained, leaving two directions free.
    """
    v=store(proposal)
    normal=normals(origin,triangles)
    records={}
    for view in views():
        if view.name in records:
            raise ValueError('Duplicate camera')
        h,_,_=view.render(origin,triangles)
        hit,_,_=view.render(v,triangles)
        lost=view.valid&(h>=0)&(hit<0)
        if not lost.any():
            records[view.name]=dict(lost=0,rows=0)
            continue
        i=np.unique(triangles[h[lost]])
        g=(normal[i]@view.camera.R[:2].T)@view.camera.R[:2]
        length=np.linalg.norm(g,axis=1)
        g/=np.maximum(length[:,None],np.finfo(float).eps)
        b=np.einsum('ij,ij->i',origin[i]-v[i],g)
        ok=(b>0)&(length>np.finfo(float).eps)
        records[view.name]=dict(lost=int(lost.sum()),rows=int(ok.sum()))
        yield i[ok],g[ok],b[ok],view.name,records[view.name]


def envelope(origin,triangles,free,indices,axes,rhs,length,*,maxiter=160):
    """Minimise integrated curvature and displacement subject to a normal bound.

    The dual multiplies by P E^-1 P^T. P selects a single projection per
    constraint. One sparse factor handles all Cartesian components. The
    active pairs can be redundant. Always check actual visibility after this
    proposal and restore any remaining lost rays at storage precision.
    """
    if not len(rhs):
        return np.zeros_like(origin),dict(steps=0,violation=0.)
    if not (free[indices].all() and (rhs>0).all() and np.isfinite(rhs).all()):
        raise ValueError('Invalid support rows')
    energy,active=operator(origin,triangles,length)
    mask=free&active
    if not mask[indices].all():
        raise ValueError('Inactive vertex selected')
    matrix=energy[mask][:,mask].tocsc()
    factor=splu(matrix,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,
                options={'SymmetricMode':True})
    ids=np.cumsum(mask)[indices]-1
    # Dimensionless variables. The screened energy has units length^4,
    # each directional inequality has units of length.
    def extend(multiplier):
        load=np.zeros((matrix.shape[0],3))
        np.add.at(load,ids,multiplier[:,None]*axes)
        return factor.solve(load*length**2)
    def loss(multiplier):
        d=extend(multiplier)
        shift=np.einsum('ij,ij->i',d[ids],axes)
        b=rhs/length
        return float(multiplier@(.5*shift-b)),shift-b
    result=minimize(loss,np.zeros(len(rhs)),method='L-BFGS-B',jac=True,
                    bounds=[(0.,None)]*len(rhs),options=dict(maxiter=maxiter))
    addition=np.zeros_like(origin)
    addition[mask]=length*extend(result.x)
    if not np.isfinite(addition).all():
        raise ValueError('Nonfinite correction')
    residual=rhs-np.einsum('ij,ij->i',addition[indices],axes)
    return addition,dict(steps=int(result.nit),status=str(result.message),active=int((result.x>0).sum()),
                         violation=float(np.maximum(0.,residual).max()),evaluations=int(result.nfev))


def proposal(original,trial,faces,views,radius,*,store=np.asarray,maxiter=160):
    before=store(trial)
    free=np.any(before!=original,axis=1)
    constraints=list(obstacles(original,trial,faces,views,store))
    if not constraints:
        return before,dict(obstacles={},steps=0,violation=0.)
    i,g,b=[np.concatenate(values) for values in zip(*(row[:3] for row in constraints))]
    delta,info=envelope(original,faces,free,i,g,b,radius,maxiter=maxiter)
    info.update(obstacles={k:details for *_,k,details in constraints},peak=np.linalg.norm(delta,axis=1).max())
    return store(before+delta),info
