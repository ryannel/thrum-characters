"""Spatially stable camera authority for fine surface detail."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from base import unit


def field_axis(v, t, radius, *, samples=3.):
    """Gradient of the blurred volume, evaluated on the original exterior.

    Convolve oriented area, not unit vertex normals. Opposite sides of
    thin folds cancel, leaving the direction of their carrier surface.
    Barycentre splats preserve integrated area as mesh density changes.
    This field only selects views. Visibility and slope residuals are
    always evaluated on the actual mesh.
    """
    if not np.isfinite(radius) or radius<=0. or samples<1:
        raise ValueError('Invalid spatial scale')
    low=v.min(0)
    width=v.max(0)-low
    step=max(radius/samples, float(width.max())/256)
    shape=np.ceil(width/step).astype(int)+3
    field=np.zeros((*shape,3),'f')
    xyz=(v-low)/step+1
    for start in range(0,len(t),120000):
        tri=t[start:start+120000]
        a,b,c=xyz[tri.T]
        face=np.cross(b-a,c-a)
        mid=(a+b+c)/3
        base=mid.astype(np.int32)
        frac=mid-base
        for sign in np.ndindex(2,2,2):
            weight=np.prod(np.where(sign,frac,1.-frac),axis=1)
            np.add.at(field,tuple((base+sign).T),face*weight[:,None])
    axis=np.zeros((len(v),3),'f')
    for k in range(3):
        blurred=gaussian_filter(field[...,k],radius/step,mode='constant')
        axis[:,k]=map_coordinates(blurred,xyz.T,order=1,mode='nearest')
    return unit(axis)

