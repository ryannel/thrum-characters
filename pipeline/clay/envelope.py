"""Caliper constraints on the cranial vault in the adjusted cameras.

For an orthographic camera the support of a projected silhouette in any
screen direction is the support of the surface in the back-rotated
direction. This remains true if the extremal surface point slides. No
point of the crown has to be identified with a specific template vertex.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter1d
from base import ramp
from .volume import controls


def readings(panels):
    θ=np.deg2rad(np.arange(-68.,69.,2.))
    directions=np.stack((np.sin(θ),np.cos(θ)),axis=1)
    data={}
    for name,o in panels.items():
        if not o.top>1 or not (o.lo[o.rows].min()>1 and o.hi[o.rows].max()<o.w-2):
            continue
        cam=o.cam
        y=np.where(o.mask.any(0),o.mask.argmax(0),o.h)
        x=np.where(y<o.h)[0]
        if len(x)<8:
            continue
        # Max over foreground pixel centres. Compensate for digitisation
        # with half a pixel along the ray before converting to model mm.
        target=(np.c_[x-cam.x,cam.y-y[x]]@directions.T).max(0)+.5
        data[name]=(directions@cam.R[:2],target/cam.scale)
    return data


def residual(points,data,span):
    above=np.flatnonzero(points[:,1]>0.)
    xyz=points[above]+[0.,0.,80.]
    hull=above[ConvexHull(xyz).vertices]
    values=points[hull]+[0.,0.,80.]
    index=[]; unit=[]; residuals=[]; weights=[]
    for name,(axes,goal) in data.items():
        projections=axes@values.T
        k=projections.argmax(1)
        error=goal-projections[np.arange(len(k)),k]
        # Smooth over angle to remove the one-pixel support staircase.
        # Taper before the brow, pinnae and other non-convex features.
        w=ramp(.43,.88,values[k,1]/span)
        keep=w>0.
        index.extend(hull[k[keep]])
        unit.extend(axes[keep])
        residuals.extend(gaussian_filter1d(error,1.5)[keep])
        weights.extend(w[keep])
    return np.asarray(index,int),np.asarray(unit),np.asarray(residuals),np.asarray(weights)


def score(points,data,span):
    _,_,err,w=residual(points,data,span)
    return float(np.sqrt(np.average(err**2,weights=w)))


def refine(body,surface,data,span):
    """Fit a smooth 3-D displacement field without touching the face."""
    if len(data)<3:
        return np.zeros_like(body)
    B,P=controls(body,surface.ids,.42*span,span)
    B=B.multiply(ramp(.47,1.04,body[:,1]/span)[:,None]).tocsr()
    use=np.flatnonzero(B.getnnz(axis=0))
    B=B[:,use].tocsr()
    P=P[use][:,use]
    base=sparse.block_diag([P]*3,format='csr')
    L=surface.S@B[surface.ids]
    unknown=np.zeros(base.shape[0])
    shift=np.zeros_like(body)
    for _ in range(4):
        index,axes,err,w=residual(surface.smooth(body+shift),data,span)
        if not len(index):break
        row=L[index]
        A=sparse.hstack([row.multiply(x[:,None]) for x in axes.T],format='csr')
        # Equal total weight per view and per angular interval.
        # Inconsistent rays receive bounded influence.
        mass=w*(span*np.deg2rad(2.)/len(data))/(1+(err/(.032*span))**2)
        W=A.multiply(mass[:,None])
        update=spsolve((base+W.T@A).tocsc(),W.T@err-base@unknown)
        unknown+=update
        shift=B@unknown.reshape(3,-1).T
    return shift
