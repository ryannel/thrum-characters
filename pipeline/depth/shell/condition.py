"""Condition changes on the connected surface, with no anatomical labels."""
import numpy as np
from base import unit
from .surface import average,normals
from .outline import constraints,votes


def fair(v,t,move,*,bend=.15,stretch=.1,passes=4):
    """Minimise displacement strain and final-surface roughness separately.

    In a degree weighted inner product the normalised Laplacian is symmetric
    with spectrum in [0,2]. The explicit step below is stable for that whole
    interval, even on an obtuse triangle. Use on an evenly sampled surface.
    """
    if bend<0 or stretch<0:
        raise ValueError('Negative stiffness')
    g=average(t,len(v))
    step=1./(1.+2.*stretch+4.*bend)
    dx=v-(g@v)
    d=move.copy()
    for _ in range(passes):
        strain=d-(g@d)
        curvature=dx+strain
        d-=step*(d-move+stretch*strain+bend*(curvature-g@curvature))
    return d


def diffuse(g,q,n):
    for _ in range(n):
        q=.75*(g@q)+.25*q
    return q


def fit_extent(v,t,images,span,*,pitch=.012,rim=8.,depth=.22,iterations=10,floor=.22,
               reach=.052,axis=1.,poles=.1,rigidity=.02):
    """Conditional normal displacement from all measured contours and ranges.

    At tangency directly measure displacement along the screen normal.
    Elsewhere project the range residual on the current surface normal.
    Propagate information through the mesh, never across an image edge.
    """
    g=average(t,len(v))
    n=normals(v,t)
    guide=unit(diffuse(g,n,iterations))
    data=np.zeros((len(v),2))
    info={}
    bound=reach*span
    for i,e in enumerate(images):
        ref=constraints(e,pitch*span)
        dz,zw,ds,sw=votes(v,t,guide,ref,e,span)
        # votes uses a lower silhouette reliability for the extra poles.
        authority=e.gain*(axis if i==0 else 1.)*(1. if e.silhouette else poles)
        zw*=depth*authority
        sw*=rim*authority
        data[:,0]+=bound*(zw*np.tanh(dz/bound)+sw*np.tanh(ds/bound))
        data[:,1]+=zw+sw
        info[e.name]=dict(contour=float(np.sum(sw*np.abs(ds))/(sw.sum()+1.e-8)),
                          range=float(np.sum(zw*np.abs(dz))/(zw.sum()+1.e-8)))
    values=diffuse(g,data,iterations)
    movement=values[:,0]/np.maximum(values[:,1]+floor,1.e-12)
    return guide*movement[:,None]+rigidity*(g@v-v),info
