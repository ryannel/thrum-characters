"""Locate short folds without treating every isolated normal change as relief."""
import numpy as np
from scipy import ndimage

from .turns import ramp


def evidence(normals, valid, *, small=2, large=7, radius=8):
    """Strength and coherence of the change in slope across two spacings.

    A constant or linearly turning field has zero response. The two
    directions of differentiation form a 2 by 2 structure tensor, summed
    over vector components and averaged over a square neighbourhood.
    Rotating all normals together preserves this tensor. Only confidence
    is spatially aggregated. The fitting target stays on the original ray.

    Do not look across unsupported samples. Expand each missing sample
    by the support of both the derivative and the tensor window.
    """
    if (valid.ndim!=2 or valid.dtype!=bool or normals.shape!=valid.shape+(3,) or
            not all(isinstance(n,int) for n in (small,large,radius)) or
            not 0<small<large or radius<1 or min(valid.shape)<=2*(large+radius) or
            not np.isfinite(normals[valid]).all()):
        raise ValueError("Check normal field, support and fold spacing")
    field = np.where(valid[...,None],normals,0.)
    def change(axis):
        def derivative(r):
            return (np.roll(field,-r,axis)-np.roll(field,r,axis))*(.5/r)
        return np.degrees(derivative(small)-derivative(large))
    x,y = change(1),change(0)
    def mean(a,b):
        return ndimage.uniform_filter(np.einsum("ijk,ijk->ij",a,b,dtype=float),2*radius+1)
    xx,xy,yy = mean(x,x),mean(x,y),mean(y,y)
    spread = np.hypot(xx-yy,2*xy)
    energy = np.maximum(xx+yy,0.)
    interior = ndimage.minimum_filter(valid,2*(large+radius)+1,mode="constant")
    amplitude = np.sqrt(.5*(energy+spread))
    coherence = (spread/np.maximum(energy,1.e-10)).clip(0.,1.)
    return np.where(interior,amplitude,0.),np.where(interior,coherence,0.)


def confidence(normals, valid):
    """Keep pronounced forms and faint persistent lines, discount faint spots."""
    change,coherence = evidence(normals,valid)
    line = ramp(change,.25,.60)*ramp(coherence,.45,.75)
    return np.maximum(line,ramp(change,.7,1.8))


def facing(camera, xy, normals):
    """Local cosine to the actual camera ray, in a right/down pixel chart."""
    if (xy.ndim!=2 or xy.shape[1]!=2 or normals.shape!=(len(xy),3) or
            not np.isfinite(xy).all() or not np.isfinite(normals).all()):
        raise ValueError("Check projected coordinates and point normals")
    q = (xy-camera.center)*(camera.inverse_distance/camera.scale)
    projected = normals[:,2]-q[:,0]*normals[:,0]+q[:,1]*normals[:,1]
    denom = np.linalg.norm(normals,axis=1)*np.sqrt(1.+np.sum(q*q,axis=1))
    return (projected/np.maximum(denom,1.e-10)).clip(-1.,1.)
