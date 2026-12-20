"""Symmetric silhouette correspondences at the visible projected contour."""
import numpy as np
from scipy.spatial import cKDTree
import cv2
from ..section import raster_camera
from .condition import diffuse
from .outline import constraints
from base import unit


def edge(mask):
    eroded=cv2.erode(np.uint8(mask),np.ones((3,3),'uint8'))
    y,x=np.nonzero(mask & (eroded==0))
    return np.column_stack([x,y])


def fit(v,t,images,span,*,pitch=.0065,window=.095,bound=.073,anchor=4.,
        poles=.25,ridge=.10,iterations=7,gravity=1.,smooth=2):
    """Fit observable widths on the existing surface and leave depth free.

    Rasterise the complete surface in each recovered camera. Match the
    silhouette in both directions. Each silhouette point observes at most
    one displacement component. A neighbour propagates that information
    independently of how well its own ray is observed.
    """
    from .surface import average
    g=average(t,len(v))
    a=np.zeros((len(v),3,3))
    b=np.zeros_like(v,dtype=float)
    w=np.zeros(len(v))
    diag={}
    p,q,r=v[t.T]
    area=.5*float(np.sum(np.linalg.norm(np.cross(q-p,r-p),axis=1)))
    typical=np.sqrt(area/len(v))
    passes=max(1,int(round(1.7*(window*span/typical)**2)))
    for index,e in enumerate(images):
        cam,domain,sdf,_,normal,valid,_=constraints(e,pitch*span)
        pos=np.float32(cam.project(v))
        hit,bc,d=raster_camera(cam,pos,t,*domain.shape[::-1])
        src=edge(hit>=0)
        ref=edge(domain)
        if not len(src) or not len(ref):continue
        d0,at=cKDTree(ref).query(src)
        d1,back=cKDTree(src).query(ref)
        initial=np.concatenate([d0,d1])/cam.scale
        diag[e.name]=np.percentile(initial,[50,90,95,100]).tolist()
        u=np.vstack([src,src[back]])
        target=np.vstack([ref[at],ref])
        current=np.r_[np.arange(len(src)),back]
        # Share the influence of a vertex reached by multiple missing points.
        scale=np.clip(1./np.bincount(current)[current],.05,1.)
        row=(u[:,1],u[:,0])
        direction=unit((target-u)*[1.,-1.])@cam.R[:2]
        travel=bound*span*np.tanh(initial/(bound*span))
        # Near zero compare the actual contour normals to avoid moving a
        # coincident outline while another camera pulls on the surface.
        field=cv2.GaussianBlur(np.float32(sdf),(0,0),1.85)
        y,x=np.gradient(field)
        normal=unit(np.stack([-x[row],y[row]],1))@cam.R[:2]
        direction=np.where((initial==0.)[:,None],normal,direction)
        wt=scale*e.gain/(cam.scale*typical)*min(3.,max(1.,window*span/typical))
        wt*=1./np.sqrt(1.+(initial/(span*.126))**2)
        wt*=(anchor if not index else 1.)*(1. if e.silhouette else poles)
        coeff=bc[row]
        bary=np.c_[1.-coeff.sum(1),coeff]
        faces=t[hit[row]]
        for k in range(3):
            idx=faces[:,k]
            conf=bary[:,k]*wt
            moment=conf[:,None]*direction
            np.add.at(a,idx,moment[:,:,None]*direction[:,None,:])
            np.add.at(b,idx,moment*travel[:,None])
            np.add.at(w,idx,conf)
    info=diffuse(g,np.c_[a.reshape(len(v),-1),b,w],passes)
    H=info[:,:9].reshape(-1,3,3)
    rhs=info[:,9:12]
    signal=info[:,12]
    shift=np.linalg.solve(H+np.eye(3)[None]*ridge,rhs[:,:,None])[:,:,0]
    return diffuse(g,shift,smooth),diag
