"""Silhouette bounds corroborated by opposing cameras.

This operator has no anatomical coordinates or regions. The mask is the
fixed interior of the observed foreground. Its one-pixel erosion and
the unknown subpixel location of its border have separate allowances.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy import sparse
from .camera import Camera
from .envelope import directions
from raster import sample


@dataclass(frozen=True)
class Outline:
    camera: Camera
    interior: np.ndarray
    erosion: int = 1

    def __post_init__(self):
        if (self.interior.ndim!=2 or self.interior.dtype!=bool or not self.interior.any()
                or self.erosion<0 or int(self.erosion)!=self.erosion):
            raise ValueError('Expected observed foreground and its erosion in pixels')
        self.interior.setflags(write=False)

    def exterior(self,vertices):
        """Excess distance beyond the observed mask, in world units."""
        mask = self.interior.astype('uint8')
        sdf = (cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
              -cv2.distanceTransform(mask,cv2.DIST_L2,5))
        sdf = cv2.GaussianBlur(sdf,(0,0),1.1)
        gradient = -np.dstack(np.gradient(sdf)[::-1])
        xy = self.camera.project(vertices)[:,:2]
        x,y = xy.T
        gap = sample(sdf,xy)-np.sqrt(2.)*(self.erosion+.5)
        # A cropped part of a mask says nothing about a point outside the frame.
        valid = (x>1)&(y>1)&(x<mask.shape[1]-2)&(y<mask.shape[0]-2)&(gap>0)
        d = np.where(valid,gap/self.camera.scale,0.)
        g = np.zeros_like(vertices,dtype=float)
        if valid.any():
            g[valid] = directions(gradient,xy[valid],self.camera)
        return d,g


def pairs(outlines):
    """Mutual nearest antipodes. A duplicate heading is not a second vote."""
    keys = sorted(outlines)
    if len(keys)<2:
        return []
    axis = np.stack([outlines[k].camera.R[2] for k in keys])
    dot = axis@axis.T
    nearest = np.argmin(dot,axis=1)
    return [(keys[i],keys[j]) for i,j in enumerate(nearest)
            if i<j and nearest[j]==i and dot[i,j]<0.]


def supported(outlines,vertices,limit):
    """Request a correction only if both estimated excesses exceed the limit."""
    if not np.isfinite(limit) or limit<=0 or not np.isfinite(vertices).all():
        raise ValueError('Expected a positive length and finite vertices')
    for a,b in pairs(outlines):
        da,ga = outlines[a].exterior(vertices)
        db,gb = outlines[b].exterior(vertices)
        ids = np.flatnonzero((da>limit)&(db>limit))
        for key,d,g in ((a,da,ga),(b,db,gb)):
            yield key,ids,g[ids],d[ids]


def rows(outlines,vertices,maps,mass,confidence,limit,noise,stats=None):
    """Use the surface mass and one pixel diagonal for outline uncertainty.

    Solve the two image displacements jointly in the supplied basis. This
    is a soft linearisation around the input geometry. No observation is
    moved and no score mask depends on which samples are constrained.
    """
    if (mass.shape!=(len(vertices),) or not np.isfinite(mass).all() or np.any(mass<0.)
            or not np.isfinite(noise) or noise<=0. or len(maps)!=3):
        raise ValueError('Invalid surface mass, basis or noise scale')
    for key,ids,g,d in supported(outlines,vertices,limit):
        c = confidence[key]
        if (c.shape!=mass.shape or not np.isfinite(c).all() or np.any((c<0)|(c>1))):
            raise ValueError('Invalid confidence')
        live = (mass[ids]>0)&(c[ids]>0)
        ids,g,d = ids[live],g[live],d[live]
        if stats is not None:
            stats[key] = dict(active=len(ids),area=float(mass[ids].sum()),
                              peak=float(d.max()) if len(d) else 0.)
        if not len(ids):
            continue
        ratio = noise*outlines[key].camera.scale/np.sqrt(2.)
        block = sum(B[ids].multiply(a[:,None]) for B,a in zip(maps,g.T,strict=True))
        yield sparse.csr_matrix(block),d,(mass*c)[ids]*ratio**2
