"""Locate and move the exterior of an open sheet within its original cells.

An outline determines the transverse position of a contour. It supplies
no depth. Preserve the existing tangent planes and verify the projection
again on the exported surface.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import projective, dihedral, pinned, contour


@dataclass
class Crossings:
    point: np.ndarray
    step: np.ndarray
    position: np.ndarray
    target: np.ndarray
    found: np.ndarray
    inside: np.ndarray


def crossings(pixels,mask,alpha,*,margin=.06):
    """Match one clear half-opacity transition per original open cell edge.

    A missed transition or a second nearby crossing leaves the point alone.
    Keep the vertex strictly on the original foreground/background segment.
    Pixel coordinates are centres on the original fitting grid.
    """
    if (pixels.ndim!=2 or pixels.shape[1]!=2 or not len(pixels) or
            not np.isfinite(pixels).all() or mask.dtype!=bool or mask.ndim!=2 or
            alpha.ndim!=2 or alpha.dtype!=np.uint8 or
            alpha.shape[0]*mask.shape[1]!=alpha.shape[1]*mask.shape[0] or
            len(alpha)<len(mask) or not 0.<margin<.5):
        raise ValueError("Check outline camera, pixels and opacity")
    moving=np.abs(pixels-np.rint(pixels))>.001
    if not (moving.sum(axis=1)==1).all():
        raise ValueError("Expected one fractional coordinate per contour vertex")
    lo=np.floor(np.where(moving,pixels,np.rint(pixels))).astype(int)
    if lo.min()<1 or (lo+2>=mask.shape[::-1]).any():
        raise ValueError("Clipped exterior")
    a,b=lo.T
    step=moving.astype(int)*np.where(mask[b,a],1,-1)[:,None]
    point=lo+np.where(step<0,1,0)
    x,y=point.T
    u,v=(point+step).T
    if not mask[y,x].all() or mask[v,u].any():
        raise ValueError("Contour does not separate occupied and empty rays")
    scale=len(alpha)/len(mask)
    t=np.linspace(-.75,1.75,41)
    q=(point[:,None]+.5+t[None,:,None]*step[:,None])*scale-.5
    values=ndimage.map_coordinates(alpha,[q[...,1],q[...,0]],order=1,output=float,mode="nearest")-127.5
    signs=values>=0.
    hits=signs[:,:-1]&~signs[:,1:]
    found=(np.sum(signs[:,:-1]!=signs[:,1:],axis=1)==1)&hits.any(axis=1)
    k=hits.argmax(axis=1)
    rows=np.arange(len(point))
    a,b=values[rows,k],values[rows,k+1]
    slope=(a-b)/(scale*(t[1]-t[0]))
    found&=slope>=16.
    fraction=t[k]+a/np.maximum(a-b,1.e-6)*(t[1]-t[0])
    inside=found&(fraction>margin)&(fraction<1.-margin)
    position=np.sum((pixels-point)*step,axis=1)
    target=np.where(found,np.clip(fraction,margin,1.-margin),position)
    return Crossings(point,step,position,target,found,inside)


def transfer(camera,chart,xy,tri,free,*,turns=1.,length=.003,chain=None,bend=0.):
    """Carry the pre-existing directions across a small change of outline.

    A one-ring average of the old projected slopes supplies the initial
    position. Optimise the true perspective angles with the interior held
    fixed. Do not copy background normals onto the silhouette.
    """
    if (chart.shape!=(len(free),3) or xy.shape!=(len(free),2) or free.ndim!=1
            or free.dtype!=bool or not free.any() or not np.isfinite(chart).all() or
            np.any(abs(xy[~free]-chart[~free,:2])>1.e-10) or not 0.<=turns<=20.):
        raise ValueError("Check the fixed interior and free contour")
    before=chart[:,:2]
    inv=projective.coordinates(camera,chart[:,2])
    matrix,area=projective.coefficients(before,tri,camera)
    _,new_area=projective.coefficients(xy,tri,camera)
    n,_=projective.normals(matrix,inv[tri])
    # Inverse distance is affine in screen space on each triangular plane.
    slope=np.einsum("ijk,ik->ij",matrix[:,:2],inv[tri])*[-1.,1.]
    def add(x):
        return np.bincount(tri.ravel(),np.repeat(x,3),minlength=len(xy))
    mass=add(area)
    if np.any(mass<=0):
        raise ValueError("Contour patch has unused vertices")
    grad=np.column_stack([add(area*a)/mass for a in slope.T])
    start=inv+projective.dot(grad,xy-before)
    z=start/(camera.scale+camera.inverse_distance*start)
    prior=pinned.area_weighted(tri,new_area,len(xy))
    planes=projective.objective(xy,tri,camera,z,z,z,prior,n,length=length,gain=0.)
    planes.motion *= .03
    job=dihedral.preserve(planes,turns,floor=.25*turns) if turns else planes
    if bend:
        job=contour.constrain(job,xy,chain,gain=bend,tolerance=.34)
    answer,loss=pinned.solve(job,free,passes=6)
    return np.column_stack((xy,np.where(free,answer,chart[:,2]))),loss
