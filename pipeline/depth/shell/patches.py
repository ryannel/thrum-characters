"""Anatomy-independent, reversible patch matches for projected structure.

The matching image is a band of the signed camera-space unit normal. Masked
averaging prevents a background colour from drawing a fictitious edge across
a patch. Two rays that support the same fold constrain one shared 3D motion.
All scores must still be computed in the unmodified sensor coordinates.
"""
import cv2
import numpy as np
from base import ramp
from .match import blur, raster_normals
from .outline import constraints


def band(image,valid,scale,inner,outer):
    use=np.float32(valid)
    im=np.where(valid[...,None],image,0.).astype('f')
    def avg(r):
        mass=blur(use,r)
        return blur(im,r)/np.maximum(mass,.02)[...,None],mass
    fine,mass=avg(inner*scale)
    broad,_=avg(outer*scale)
    return (fine-broad)*ramp(.3,.95,mass)[...,None]


def peak(image,box,x,y,r,reach,prior):
    region=image[y-r-reach:y+r+reach+1,x-r-reach:x+r+reach+1]
    scores=cv2.matchTemplate(region,box,cv2.TM_CCORR_NORMED)
    preferred=scores-prior
    j,i=divmod(int(np.argmax(preferred)),scores.shape[1])
    if i==0 or j==0 or i==len(scores)-1 or j==len(scores)-1:
        return None
    def sub(a,b,c):
        return .5*(c-a)/max(float(2*b-a-c),1.e-6)
    x0=sub(*preferred[j,i-1:i+2])
    y0=sub(*preferred[j-1:j+2,i])
    return np.array([i-reach+x0,j-reach+y0]),float(scores[j,i]),float(scores[reach,reach])


def centres(a,b,mask,scale,*,radius=.32,search=.29,step=.16,
            inner=.018,outer=.11,penalty=.08,cycle=.06):
    """For each distinct structure require a match in the reverse direction."""
    h,w=mask.shape
    r=max(3,round(radius*scale))
    reach=max(2,round(search*scale))
    stride=max(1,round(step*scale))
    p=r+2*reach+1
    a,b=[cv2.copyMakeBorder(q,p,p,p,p,cv2.BORDER_CONSTANT) for q in (a,b)]
    yy,xx=np.mgrid[-reach:reach+1,-reach:reach+1]
    prior=np.float32(penalty*(xx**2+yy**2)/(reach*reach))
    out=[]
    for j in range(stride//2,h,stride):
        for i in range(stride//2,w,stride):
            if not mask[j,i]:
                continue
            x,y=i+p,j+p
            tile=a[y-r:y+r+1,x-r:x+r+1]
            energy=np.sqrt(np.sum(tile*tile))/(2*r+1)
            if energy<.038:
                continue
            match=peak(b,tile,x,y,r,reach,prior)
            if match is None:
                continue
            shift,s,zero=match
            if s<.3:
                continue
            u,v=np.rint(shift).astype('i')+[x,y]
            test=peak(a,b[v-r:v+r+1,u-r:u+r+1],u,v,r,reach,prior)
            if test is None:
                continue
            rev,s2,_=test
            discrepancy=np.linalg.norm(shift+rev)/scale
            weight=(ramp(.3,.74,min(s,s2)) * ramp(cycle,.2*cycle,discrepancy)
                    * ramp(.038,.19,energy))
            if weight>.001:
                out.append((i,j,*shift,weight,s,zero,energy,discrepancy))
    return np.asarray(out).reshape(-1,9)


def matches(actual,seen,normal,valid,scale,*,inner=.018,outer=.11,**kw):
    a=band(actual,seen,scale,inner,outer)
    b=band(normal,valid,scale,inner,outer)
    return centres(a,b,seen,scale,**kw)


def find(v,t,n,e,span,*,pitch=.017,**kw):
    ref=constraints(e,pitch*span)
    camera,domain,sdf,z,target,valid,ratio=ref
    n0,seen,d=raster_normals(camera,domain.shape[::-1],v,t,n)
    mask=domain & (valid>.5) & (target[:,:,2]>0.)
    matches0=matches(n0,seen,target,mask,camera.scale*span,**kw)
    return matches0,camera,seen,d

