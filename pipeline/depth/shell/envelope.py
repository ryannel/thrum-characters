"""Match widths on visible scan lines in fixed camera coordinates.

A width vote measures a single component of movement. Nearby votes may
observe additional components, so accumulate their information matrices
before solving. Neither the source image nor its mask is ever deformed.
"""
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
from base import ramp
from ..section import raster_camera
from .outline import constraints


def row_ends(mask):
    return np.column_stack((mask.argmax(1),mask.shape[1]-1-mask[:,::-1].argmax(1)))


def scanlines(screen,ref,z,c,axis):
    """Match both ends of a foreground interval at one fixed coordinate.

    The first hit determines the 3D sample. An edge exposed in only one
    view can still constrain width. A completely missing scan line has no
    correspondence and stays a miss in the independent coverage report.
    """
    s,m=(screen.T,ref.T) if axis else (screen,ref)
    rows=np.flatnonzero(s.any(1)&m.any(1))
    u=row_ends(s[rows]).ravel()
    target=row_ends(m[rows]).ravel()
    other=np.repeat(rows,2)
    x,y=(other,u) if axis else (u,other)
    q=np.column_stack([x,y,z[y,x]])
    p=c.unproject(q)
    moved=q.copy()
    moved[:,axis]=target
    direction=c.R[axis]*(-1. if axis else 1.)
    shift=(c.unproject(moved)-p)@direction
    return p,direction,shift


def interpolate(v,rows,radius,penalty,*,samples=2.3):
    """Gaussian weighted local least squares in physical units.

    Normalize by the mass of one infinitely long observed line. Thus the
    ridge and the motion for the same scan stay stable under resampling.
    """
    if radius<=0. or penalty<=0.:
        raise ValueError('Nonpositive support or stiffness')
    lo=v.min(0)
    width=v.max(0)-lo
    step=max(radius/samples,width.max()/172)
    sigma=radius/step
    shape=np.ceil(width/step).astype(int)+3
    field=np.zeros((*shape,9),'f')
    triu=np.triu_indices(3)
    for p,d,value,w in rows:
        record=np.empty((len(w),9),'f')
        # A scan line shares one direction. Interior contours constrain
        # only their individual screen-space perpendiculars.
        d=np.broadcast_to(d,(len(w),3))
        record[:,:6]=d[:,triu[0]]*d[:,triu[1]]
        record[:,6:]=d*value[:,None]
        record*=w[:,None]
        grid=(p-lo)/step+1.
        local=np.all((grid>=0)&(grid<shape-1),axis=1)
        record=record[local]
        low=grid[local].astype(int)
        frac=grid[local]-low
        for sign in np.ndindex(2,2,2):
            wt=np.prod(np.where(sign,frac,1.-frac),axis=1)
            np.add.at(field,tuple((low+sign).T),record*wt[:,None])
    result=np.empty((len(v),9),'f')
    coords=((v-lo)/step+1.).T
    for k in range(9):
        f=gaussian_filter(field[...,k],sigma,mode='constant',truncate=3.65)
        result[:,k]=map_coordinates(f,coords,order=1,mode='constant')
    data=result*(2.*np.pi*sigma*sigma/step)
    a=np.zeros((len(v),3,3),'f')
    a[:,triu[0],triu[1]]=data[:,:6]
    a[:,triu[1],triu[0]]=data[:,:6]
    a+=np.eye(3,dtype='f')*penalty
    return np.linalg.solve(a,data[:,6:,None])[:,:,0]


def fit(v,t,images,span,*,pitch=.0065,radius=.14,penalty=.22,huber=.075,limit=.072,
        anchor=2.5,height=.55,poles=.12,exterior=False):
    rows=[]
    report={}
    for i,e in enumerate(images):
        c,mask,*rest=constraints(e,pitch*span)
        hit,bc,d=raster_camera(c,np.float32(c.project(v)),t,*mask.shape[::-1],exterior_only=exterior)
        seen=hit>=0
        alpha=e.gain*(anchor if i==0 else 1.)*(1. if e.silhouette else poles)
        error=[]
        for axis in (0,1):
            p,dir,raw=scanlines(seen,mask,d,c,axis)
            if not len(raw):continue
            base=alpha*(height if axis else 1.)/c.scale
            weight=base/np.sqrt(1.+(raw/(span*huber))**2)
            move=span*limit*np.tanh(raw/(span*limit))
            rows.append((p,dir,move,weight))
            error.append(np.percentile(abs(raw),[50,90,95,100]).tolist())
        report[e.name]=error
    return interpolate(v,rows,radius*span,penalty),report

