"""Detect local turns in a normal estimate near a detached colour boundary.

Use signed profiles across the boundary. All distances refer to the current
registered chart. Only the strength of the proposed change is tapered.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


# Half-width of a profile and minimum length of supported contour.
REACH = 12


@dataclass
class Profiles:
    pixels: np.ndarray
    positions: np.ndarray
    axis: np.ndarray
    supported: np.ndarray

    def angles(self, field):
        """Signed tilt across the mark. Interpolate vectors before taking angles."""
        values = np.stack([ndimage.map_coordinates(field[...,i],self.positions,order=1)
                           for i in range(3)],axis=-1)
        if (not np.isfinite(values[self.supported]).all() or
                np.any(np.linalg.norm(values[self.supported],axis=-1)<.5)):
            raise ValueError("Incomplete radial measurements")
        along = np.sum(values*self.axis[:,None,:],axis=-1)
        return np.degrees(np.arctan2(along,values[...,2]))

    def statistics(self, normal, estimates):
        """Excess over both flanks and the strongest depth bend."""
        def spans(field):
            row = self.angles(field)
            # Four samples apart. Midpoints at -4 through +4, opposite
            # strips from 7 to 10 on each side.
            delta = np.abs((row[:,4:]-row[:,:-4]+180.)%360.-180.)
            return delta[:,6:-6].max(1),.5*(delta[:,:4].mean(1)+delta[:,-4:].mean(1))
        if not estimates:
            raise ValueError("No depth slopes to compare")
        actual,adjacent = spans(normal)
        strongest = np.maximum.reduce([spans(d)[0] for d in estimates])
        return actual-np.maximum(adjacent,strongest),actual,adjacent


def profiles(mark, valid):
    if (mark.shape!=valid.shape or mark.ndim!=2 or mark.dtype!=bool or valid.dtype!=bool or
            not mark.any() or mark.all() or ndimage.label(mark)[1]!=1):
        raise ValueError("Expected one detached colour region")
    cy,cx = ndimage.center_of_mass(mark)
    y,x = np.nonzero(mark&~ndimage.binary_erosion(mark))
    r = np.hypot(x-cx,y-cy)
    if np.min(r)<=REACH:
        raise ValueError("Too small for separate flanks")
    dx,dy = (x-cx)/r,(y-cy)/r
    # Screen rows increase downwards. Report directions in the camera frame.
    axis = np.stack([dx,-dy,np.zeros_like(dx)],axis=-1)
    t = np.arange(-REACH,REACH+1)+.5
    loc = np.stack([y[:,None]+dy[:,None]*t,x[:,None]+dx[:,None]*t])
    ok = ndimage.map_coordinates(valid.astype(float),loc,order=1)>.999
    inside = ndimage.map_coordinates(mark,loc,order=0)
    # Reject another boundary on either flank.
    seen = ok.all(axis=1)&inside[:,:REACH-1].all(1)&~inside[:,REACH+1:].any(1)
    return Profiles(np.column_stack([x,y]),loc,axis,seen)


def seeds(samples, excess):
    """Require one profile length of evidence and a local majority."""
    if excess.shape!=samples.supported.shape or not np.isfinite(excess[samples.supported]).all():
        raise ValueError("Missing excess angles")
    flag = samples.supported&(excess>5.)
    if flag.sum()<2*REACH:
        return np.zeros_like(flag),flag
    points = samples.pixels
    neighbours = cKDTree(points).query_ball_point(points,REACH)
    enough = np.array([flag[idx].sum()>=max(8,len(idx)/2.) for idx in neighbours])
    return enough&samples.supported,flag


def ramp(x):
    t = np.clip(x,0.,1.)
    return t*t*(3.-2.*t)


def confidence(mark, valid, normal, estimates):
    if (not estimates or any(t.shape!=mark.shape+(3,) for t in (normal,*estimates))):
        raise ValueError("Mismatched direction fields")
    samples = profiles(mark,valid)
    delta,_,_ = samples.statistics(normal,estimates)
    pick,flag = seeds(samples,delta)
    note = dict(total=len(pick),seen=int(samples.supported.sum()),
                excess=int(flag.sum()),selected=int(pick.sum()))
    weight = np.zeros_like(mark,dtype=float)
    if pick.any():
        start = np.zeros_like(mark)
        x,y = samples.pixels[pick].T
        start[y,x] = True
        distance = ndimage.distance_transform_edt
        weight = ramp((REACH-distance(~start))/6.)*ramp((distance(valid)-1.)/5.)
    return weight,note
