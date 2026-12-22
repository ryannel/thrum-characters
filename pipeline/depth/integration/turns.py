"""Preserve local changes in surface direction confirmed at two image scales."""
import numpy as np
from scipy import ndimage


def ramp(value, low, high):
    a = np.clip((value-low)/(high-low),0.,1.)
    return a*a*(3.-2.*a)


def supported(frame, crop, valid, *, radius=3):
    """Where do both maps curve in the same direction?

    Compare the two signed, two-sided differences as one six-vector.
    A constant sensor offset cancels. Require an unbroken observed square
    before extending confidence to the affected sides of the feature.
    This propagates a weight only. Each normal stays on its own ray.
    """
    if (valid.ndim!=2 or valid.dtype!=bool or frame.shape!=valid.shape+(3,) or
            crop.shape!=frame.shape or not isinstance(radius,int) or radius<1 or
            min(valid.shape)<2*radius+3):
        raise ValueError("Check registered direction fields and sampling radius")
    size = 2*radius+3
    interior = ndimage.minimum_filter(valid,size=size,mode="constant")
    def changes(n):
        if not np.isfinite(n[valid]).all():
            raise ValueError("Invalid measured normal")
        v = np.where(valid[...,None],n,0.)
        x = np.roll(v,-radius,axis=1)-np.roll(v,radius,axis=1)
        y = np.roll(v,-radius,axis=0)-np.roll(v,radius,axis=0)
        return np.concatenate([x,y],axis=-1)
    a,b = changes(frame),changes(crop)
    u,v = np.linalg.norm(a,axis=2),np.linalg.norm(b,axis=2)
    alignment = np.sum(a*b,axis=2)/np.maximum(u*v,1.e-12)
    strength = np.degrees(np.minimum(u,v))
    weight = ramp(strength,5.,15.)*ramp(alignment,.4,.9)
    return ndimage.maximum_filter(np.where(interior,weight,0.),size=size,mode="constant")


def midpoint_grid(z, x, y):
    """Height of a subdivided regular cell with a top-left to bottom-right diagonal.

    Coordinates are integers in the twice-sampled grid. At the centre of
    a cell the midpoint lies exactly on the diagonal. Bilinear weights
    there would mix in both vertices on the other diagonal.
    """
    if (z.ndim!=2 or x.shape!=y.shape or x.dtype.kind not in "iu" or y.dtype.kind not in "iu" or
            np.any(x<0) or np.any(y<0) or np.any(x>2*(z.shape[1]-1)) or np.any(y>2*(z.shape[0]-1))):
        raise ValueError("Check half step coordinates")
    a,b = y//2,x//2
    return .5*(z[a,b]+z[a+y%2,b+x%2])
