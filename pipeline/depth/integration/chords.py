"""Identify direction changes with no matching bend on two depth grids.

A gated estimate may replace a direction in the objective for a separate
trial. Both source grids stay intact. The alteration remains uncertain.
"""
import numpy as np
from scipy import ndimage

from . import ray_height


def unit(x):
    length = np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(length).all() or np.any(length<1.e-7):
        raise ValueError("Invalid plane direction")
    return x/length


def secants(cam, height, valid, span):
    """Measure camera-space orientation on two orthogonal log-height chords."""
    if (valid.shape!=height.shape or valid.ndim!=2 or valid.dtype!=bool or
            not isinstance(span,int) or span<1 or 2*span>=min(valid.shape)):
        raise ValueError("Check height map and span")
    measured = ndimage.minimum_filter(valid,span*2+1,mode="constant")
    if not measured.any():
        raise ValueError("No complete depth chord")
    t = ray_height.encode(cam,np.where(valid,height,0.).astype(float))*cam.scale
    x,y = np.nonzero(measured)[::-1]
    dx = (t[y,x-span]-t[y,x+span])/(2*span)
    dy = (t[y+span,x]-t[y-span,x])/(2*span)
    k = cam.inverse_distance/cam.scale
    out = np.zeros(height.shape+(3,),np.float32)
    out[measured] = unit(np.column_stack([dx,dy,1.+k*((x-cam.center[0])*dx-(y-cam.center[1])*dy)]))
    return out,measured


def unsupported(normal, estimates, valid, *, spans=(2,4)):
    """Maximum excess angle over every available depth direction.

    Require complete support for both endpoints and the intervening
    neighbourhood. Never borrow an opposite side of an outline or gap.
    """
    if (valid.ndim!=2 or valid.dtype!=bool or not estimates or not spans or
            any(not isinstance(s,int) or s<1 for s in spans) or
            any(x.shape!=valid.shape+(3,) for x in (normal,*estimates))):
        raise ValueError("Mismatched direction fields")
    core = ndimage.minimum_filter(valid,2*max(spans)+1,mode="constant")
    y,x = np.nonzero(core)
    if not len(y):
        raise ValueError("No complete turns")
    excess = np.zeros(len(y))
    for k in spans:
        for dy,dx in ((k,0),(0,k)):
            def turn(field):
                a,b = unit(field[y-dy,x-dx]),unit(field[y+dy,x+dx])
                return np.degrees(np.arccos(np.einsum("ij,ij->i",a,b).clip(-1.,1.)))
            excess = np.maximum(excess,turn(normal)-np.maximum.reduce([turn(e) for e in estimates]))
    out = np.zeros_like(core,dtype=np.float32)
    out[core] = excess
    return out,core


def selection(excess, valid, mark, border, *, width=6, radius=3, threshold=5.):
    """Count registered crossings near a discrepancy. Require a strict majority."""
    if (valid.dtype!=bool or mark.dtype!=bool or mark.shape!=valid.shape or
            not mark.any() or valid.ndim!=2 or excess.shape!=valid.shape or
            not np.isfinite(excess[valid]).all() or not np.isfinite([width,radius,threshold]).all()
            or min(width,radius,threshold)<=0 or radius>=width or len(border)!=2):
        raise ValueError("Check the measured area and colour footprint")
    x,y = border
    if (not len(x) or x.ndim!=1 or y.shape!=x.shape or min(x.min(),y.min())<0 or
            x.max()>=mark.shape[1] or y.max()>=mark.shape[0] or not valid[y,x].all()):
        raise ValueError("Missing or incomplete crossing")
    distance = ndimage.distance_transform_edt
    near = np.abs(distance(mark)-distance(~mark))<width
    seeds = near&valid&(excess>=threshold)
    reach = distance(~seeds) if seeds.any() else np.full(mark.shape,np.inf)
    count = int((reach[y,x]<=radius).sum())
    return reach,dict(total=len(x),flagged=count,active=2*count>len(x))


def radial(previous, desired, offsets):
    """Use the proposed radial slope and retain the original azimuth component."""
    if (previous.ndim!=2 or previous.shape[1]!=3 or offsets.shape!=(len(previous),2)
            or desired.shape!=previous.shape):
        raise ValueError("Incompatible planes")
    tangent = unit(np.column_stack([offsets[:,1],offsets[:,0],np.zeros(len(offsets))]))
    def split(field):
        n = unit(field)
        along = np.sum(tangent*n,axis=1,keepdims=True)
        return along, n-along*tangent
    keep,_ = split(previous)
    _,new = split(desired)
    return keep*tangent+np.sqrt(np.maximum(0.,1.-keep**2))*unit(new)
