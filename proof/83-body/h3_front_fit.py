"""Calibrate a joint estimate against its primary image before the first lock.

This moves geometric points in the camera plane. The raw images, masks,
camera, and the depth of every vertex are unchanged.
"""
from dataclasses import replace
import cv2
import numpy as np
from scipy import ndimage as ndi

from h3_closure import (HERE, Camera, on_grid, read_photo, read, normal_fit, digest, surface)
from h3_clearance import clear
from h3_transverse import detect
from h3_patch import publish


def signed(mask):
    if mask.ndim!=2 or not mask.any() or mask.all():
        raise ValueError('Need a silhouette with exterior space')
    def half(m):
        return np.maximum(cv2.distanceTransform(m.astype('uint8'),cv2.DIST_L2,5)-.5,0.)
    return half(mask)-half(~mask)


def offsets(old,target,sigma):
    """Average normal displacements where the source and target disagree."""
    if sigma<1. or old.shape!=target.shape:
        raise ValueError('Check contour scale and matching resolutions')
    a=signed(old)
    band=np.abs(a)<1.6
    gy,gx=np.gradient(cv2.GaussianBlur(a,(0,0),min(3.,.28*sigma)))
    norm=np.maximum(np.hypot(gx,gy),.25)
    distance=np.clip(a-target,-.8*sigma,.8*sigma)*band/norm
    packed=np.stack([gx*distance,gy*distance,band],axis=2).astype('f')
    smooth=cv2.GaussianBlur(packed,(0,0),sigma)
    shrink=.10/sigma
    return smooth[:,:,:2]/(shrink+smooth[:,:,2:])


class Contour:
    """Spread local displacement over triangles instead of along lines of sight."""
    def __init__(self,m,length,screen):
        from scipy.sparse.linalg import splu
        if not .001<=length<.1 or screen<=0.:
            raise ValueError('Check surface diffusion length and screen')
        v,t=m.xyz,m.faces
        n=surface.normals(v,t)
        a,_,mass=normal_fit.elements(v,t,n,n,length)
        self.matrix=splu(a.astype(float).tocsc(),permc_spec='MMD_AT_PLUS_A',
                         diag_pivot_thresh=0,options={'SymmetricMode':True,'Equil':False})
        self.mass=mass[:,None]
        self.floor=screen

    def filter(self,v,t,move,band):
        # A silhouette point whose surface slopes steeply toward the
        # camera is weak evidence for displacing a second region behind it.
        n=surface.normals(v,t)
        w=band*np.exp(-np.square(n[:,2]/.42))
        data=np.column_stack([move[:,:2]*w[:,None],w])
        for _ in range(2):
            data=self.matrix.solve(self.mass*data)
        move[:,:2]=data[:,:2]/(self.floor+np.maximum(0,data[:,2:]))
        return move


def align(m,c,mask,*,radii=(.020,.014,.010,.008,.006,.004),gain=.86,length=0.,screen=.034):
    if not np.array_equal(c.R,np.eye(3)) or getattr(c,'inverse_distance',0.):
        raise ValueError('Require a parallel front for contour calibration')
    v=m.xyz.copy()
    goal=signed(mask)
    log=[]
    shell=Contour(m,length,screen) if length else None
    for r in radii:
        model=replace(m,xyz=v)
        present=on_grid(c,model,mask.shape)[0]>=0
        score=float((present&mask).sum()/(present|mask).sum())
        flow=offsets(present,goal,r*c.scale)
        xy=c.project(v)[:,[1,0]].T
        move=np.zeros_like(v)
        for k in (0,1):
            speed=ndi.map_coordinates(flow[:,:,k],xy,order=1,mode='nearest')
            move[:,k]=speed*gain*(1-2*k)/c.scale
        if shell:
            d=ndi.map_coordinates(signed(present),xy,order=1,mode='nearest')/c.scale
            band=np.exp(-np.square(d/.004))
            move=shell.filter(v,m.faces,move,band)
        proposed=normal_fit.guarded_update(v.astype('f'),m.faces,move.astype('f'))
        report={}
        v=clear(v,m.faces,proposed,tag='contour',log=report).astype(float)
        log.append(dict(before=score,radius=r,**report))
        print('front',round(100*score,3),'%',flush=True)
    if not np.array_equal(m.xyz[:,2],v[:,2]) or detect(v,m.faces)[0]:
        raise ValueError('Depth changed or surface crossed during outline fitting')
    return replace(m,xyz=v),dict(contour=log)


def apply(m,row,**options):
    f=row['frames'][0]
    photo=read_photo(f['job'],read(HERE/'h3-turns.json')['files'],row['span'],f['name'],
                     factor=f['shape'][0]//1023)
    v=replace(photo.view,camera=Camera(**f['camera']))
    if any(f[k]!=value for k,value in v.record().items()):
        raise ValueError('Unknown front guide')
    return align(m,v.camera,v.foreground,**options)


def build(token,**options):
    cfg=dict(code={p:digest(HERE/(p+'.py')) for p in ('h3_clearance','h3_patch','h3_front_fit')},
             options=options)
    return publish(token,'frontal','Front contour',
        'This joint control adjusts the contour in the front plane before any lock.',
        cfg,lambda m,row:apply(m,row,**options))
