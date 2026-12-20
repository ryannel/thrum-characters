"""Curvature correction from the strongest direct multi-view evidence."""
import cv2
import numpy as np
from base import unit,ramp
from depth.shell.surface import average,normals
from depth.shell.outline import constraints
from depth.shell.evidence import render,share
from depth.shell.match import dot
from depth.shell.fairing import smooth,iterations
from depth.shell.screen import lowpass


def strength(v,t,images,span,g,*,pitch=.0058,scale=.033,support=.013,angle=19.,head=.65):
    """Where would rounding a crease destroy an observed change in slope?"""
    n=normals(v,t)
    k=iterations(v,t,support*span)
    keep=np.zeros(len(v),'f')
    for e in images:
        c,m,sdf,z,target,valid,ratio=constraints(e,pitch*span)
        a=render(v,t,n,c,m.shape)
        sig=max(.75,scale*span*c.scale)
        use=(a[2]&m&(valid>.55)).astype('f')
        # A match requires correlated changes *and* similar amplitude.
        p=a[0]-lowpass(a[0],use,sig)
        q=target-lowpass(target,use,sig)
        stats=np.stack([2*dot(p,q),dot(p,p)+dot(q,q)],-1)
        num,den=cv2.GaussianBlur(use[...,None]*stats,(0,0),sig*.67).transpose(2,0,1)
        match=ramp(.12,.77,num/(den+.0001))
        facing=ramp(.15,head,np.minimum(a[0][...,2],target[...,2]))
        similar=ramp(np.cos(1.8*np.deg2rad(angle)),np.cos(np.deg2rad(.5*angle)),dot(a[0],target))
        w=match*facing*similar*use
        # Sum over the real first-hit footprint, with one vote per camera.
        mass=np.zeros((len(v),2),'d')
        share(mass,a,np.stack([w,np.float32(a[2])],-1),np.ones_like(w),t)
        m1,m2=smooth(g,np.float32(mass),k).T
        keep=np.maximum(keep,m1/np.maximum(.05,m2))
    return keep


def shape(v,t,images,span,*,radius=.04,hold=.93,level=.66,retain=.84,limit=.03,**kw):
    """Smooth unsupported curvature while retaining supported fine relief."""
    g=average(t,len(v))
    k=iterations(v,t,radius*span)
    confidence=strength(v,t,images,span,g,**kw)
    x=np.float32(v)
    y=smooth(g,x,k)
    step=y-x
    low=smooth(g,step,k)
    # This is a second difference at low frequency. Move in all dimensions
    # to avoid leaving narrow ridges with degenerate triangles.
    step-=retain*low
    step/=np.sqrt(1.+np.sum(step**2,axis=1,keepdims=True)/(limit*span)**2)
    move=(1.-hold*ramp(.04,level,confidence))
    move=smooth(g,np.float32(move),max(2,k//10))
    return move[:,None]*step,dict(steps=k,weight=np.round(np.percentile(move,[5,50,95]),3).tolist())

