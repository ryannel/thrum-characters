"""Audit an outline against a higher-resolution exposure, without reading its depth.

The matte is for display and disagreement checks. It is never a replacement
for an observation, an input validity flag, or a mesh intersection.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Matte:
    previous: np.ndarray
    alpha: np.ndarray
    uncertain: np.ndarray


def grid(mask, shape):
    """Expand a binary mask by pixel centres, including at non-integer ratios."""
    if (mask.dtype!=bool or mask.ndim!=2 or len(shape)!=2 or min(*shape,*mask.shape)<3 or
            shape[1]*mask.shape[0]!=shape[0]*mask.shape[1]):
        raise ValueError("Check outline, photo size and orientation")
    y,x=(np.minimum(((np.arange(n)+.5)*m/n).astype(int),m-1) for n,m in zip(shape,mask.shape))
    return mask[y[:,None],x]


def trace(rgb, prior, *, contrast=24., radius=8):
    """Resolve the edge in native RGB, using the old mask only to find its vicinity.

    Estimate exterior and interior colour on the two sides of each crossing.
    Project each *unfiltered* pixel on that line. Narrow gaps, low contrast or
    ambiguous crossings keep their old label and are explicitly counted.
    """
    if (rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3 or
            not 0<contrast<440 or not isinstance(radius,int) or radius<3):
        raise ValueError("Expected an RGB exposure and positive search distance")
    h,w=rgb.shape[:2]
    base=grid(prior,(h,w))
    if (not prior.any() or prior[:,[0,-1]].any() or prior[[0,-1]].any()):
        raise ValueError("Missing or clipped silhouette")
    # Estimate the inward direction on the coarse lattice. Distances only
    # locate the two sample bands. They are never applied to a field or photo.
    scale=h/len(prior)
    def distance(mask):
        return cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
    sdf=(distance(prior)-distance(~prior))*scale
    dy,dx=np.gradient(sdf)
    y,x=np.nonzero(grid(abs(sdf)<=radius+scale,(h,w)))
    if not len(x):
        raise ValueError("No outline transitions")
    def sample(a):
        u=((x+.5)/scale-.5).astype('f')
        v=((y+.5)/scale-.5).astype('f')
        # OpenCV remap has a 32k side limit.
        def take(b,c):
            return cv2.remap(a,b[:,None],c[:,None],cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)[:,0]
        return np.concatenate([take(u[i:i+16384],v[i:i+16384]) for i in range(0,len(u),16384)])
    du,dv=sample(dx),sample(dy)
    speed=np.hypot(du,dv)
    du,dv=(d/np.maximum(speed,.001) for d in (du,dv))
    dist=sample(sdf)
    d=np.sign(dist)*np.maximum(abs(dist)-.5*scale,0.)
    def side(sign):
        pixels=[]
        ok=np.ones(len(x),bool)
        for t in (radius,radius+2,radius+4):
            shift=sign*t-d
            i,j=np.rint(x+du*shift).astype(int),np.rint(y+dv*shift).astype(int)
            ok&=(i>=0)&(j>=0)&(i<w)&(j<h)
            i,j=np.clip(i,0,w-1),np.clip(j,0,h-1)
            ok&=base[j,i]==(sign>0)
            pixels.append(rgb[j,i])
        estimates=np.median(pixels,axis=0).astype('f')
        # At a fork (ear to temple or two fingers) an axial sample can
        # cross a second edge. Look diagonally for a clear patch on this
        # same side. Never take a colour from across the second edge.
        for c,r in ((.707,.707),(.707,-.707),(0.,1.),(0.,-1.)):
            ids=np.flatnonzero(~ok)
            if not len(ids):
                break
            u,v=du[ids],dv[ids]
            px,py=x[ids]-d[ids]*u,y[ids]-d[ids]*v
            take=np.ones(len(ids),bool)
            alternative=[]
            for t in (radius-2,radius,radius+2):
                i=np.rint(px+sign*t*(c*u-r*v)).astype(int)
                j=np.rint(py+sign*t*(c*v+r*u)).astype(int)
                take&=(i>=0)&(j>=0)&(i<w)&(j<h)
                i,j=np.clip(i,0,w-1),np.clip(j,0,h-1)
                take&=base[j,i]==(sign>0)
                alternative.append(rgb[j,i])
            estimates[ids[take]]=np.median(alternative,axis=0)[take]
            ok[ids[take]]=True
        return estimates,ok
    outside,a=side(-1)
    inside,b=side(1)
    line=inside-outside
    length=np.linalg.norm(line,axis=1)
    delta=rgb[y,x].astype('f')-outside
    ratio=(line*delta).sum(axis=1)/np.maximum(length**2,1.)
    error=np.linalg.norm(delta-line*ratio[:,None],axis=1)
    # The immediate edge can be darker than the interior, e.g. side light
    # at a temple. A sample past the interior colour in the same direction
    # is also strong evidence against the local backdrop. Keeping the prior
    # there can cut a one-pixel notch through an otherwise clean crossing.
    agreement=error<=np.maximum(12.,.35*length)
    beyond=(ratio>=.55)&(error<=ratio*length)
    ok=a&b&(speed>scale*.25)&(length>=contrast)&(agreement|beyond)
    # Keep full opacity well inside either cluster. Do not scatter flecks
    # into background whose recorded RGB varies by a few code values.
    opacity=np.clip((ratio-.08)/.84,0.,1.)
    alpha=base.astype('uint8')*255
    alpha[y[ok],x[ok]]=np.rint(255*opacity[ok]).astype('uint8')
    uncertain=np.zeros_like(base)
    uncertain[y[~ok],x[~ok]]=True
    return protect(Matte(base,alpha,uncertain))


def protect(candidate):
    """Allow simple boundary moves. Never join fingers or make a hole.

    At each pass change non-neighbouring sites only. Both colours must be
    present on axial neighbours and each must form a single arc of the ring.
    That preserves four- and eight-connectivity on both sides. Log rejections
    rather than growing or discarding entire connected components.
    """
    base=candidate.previous
    alpha=candidate.alpha.copy()
    uncertain=candidate.uncertain.copy()
    target=alpha>=128
    now=base.copy()
    y,x=np.nonzero(target!=base)
    dx=np.array([0,1,1,1,0,-1,-1,-1])
    dy=np.array([-1,-1,0,1,1,1,0,-1])
    allowed=(x>0)&(y>0)&(x<base.shape[1]-1)&(y<base.shape[0]-1)
    for _ in range(16):
        moved=0
        for phase in range(4):
            choose=allowed&((x%2+2*(y%2))==phase)&(now[y,x]!=target[y,x])
            i,j=x[choose],y[choose]
            ring=now[j[:,None]+dy,i[:,None]+dx]
            single=np.sum(ring!=np.roll(ring,1,axis=1),axis=1)==2
            axial=ring[:,::2].sum(axis=1)
            use=single&(axial>0)&(axial<4)
            now[j[use],i[use]]=target[j[use],i[use]]
            moved+=int(use.sum())
        if not moved:
            break
    rejected=now!=target
    uncertain|=rejected
    alpha[rejected]=base[rejected].astype('uint8')*255
    # Fractional opacity is meaningful at an edge only. Keep the centre
    # unchanged even when its own skin colour varies in the sampling band.
    edge=cv2.morphologyEx(now.astype('uint8'),cv2.MORPH_GRADIENT,np.ones((5,5),'uint8'))
    plain=(edge==0)&(alpha>0)&(alpha<255)
    alpha[plain]=now[plain].astype('uint8')*255
    return Matte(base,alpha,uncertain)

@dataclass(frozen=True)
class Scans:
    centre: np.ndarray
    step: np.ndarray
    offset: np.ndarray
    clear: np.ndarray
    outside: np.ndarray
    inside: np.ndarray
    radius: int

    def select(self, box):
        x,y,r,b=box
        i,j=self.centre.T
        return (i>=x)&(i<r)&(j>=y)&(j<b)

    def errors(self, mask):
        """Positions relative to the strongest photo gradient, positive outward."""
        t=np.arange(-self.radius,self.radius+2)-.5
        i,j=(self.centre[:,None,:]+self.step[:,None,:]*t[None,:,None]).astype(int).transpose(2,0,1)
        if (min(i.min(),j.min())<0 or i.max()>=mask.shape[1] or j.max()>=mask.shape[0] or
                mask.ndim!=2 or mask.dtype!=bool):
            raise ValueError("Check outline against the same native camera")
        selected=mask[j,i]
        crossings=selected[:,:-1]&~selected[:,1:]
        valid=(np.sum(selected[:,1:]!=selected[:,:-1],axis=1)==1)&crossings.any(axis=1)
        return np.where(valid,crossings.argmax(axis=1)-self.radius-self.offset,np.nan)


def scans(rgb, previous, radius=12):
    """Scan both axes independently of the colour-line fit or field validity.

    Keep cardinals where the strongest RGB jump aligns with the scan and
    has a clear neighbourhood, and report how many lack a useful crossing.
    Avoid double counting stair steps parallel to a real edge.
    """
    if (previous.dtype!=bool or previous.ndim!=2 or rgb.shape!=previous.shape+(3,)
            or rgb.dtype!=np.uint8 or radius<5):
        raise ValueError("Check photo and silhouette")
    h,w=previous.shape
    centres=[]
    steps=[]
    for axis in (0,1):
        a,b=(previous.T if axis else previous),axis==1
        j,i=np.nonzero(a[:,1:]!=a[:,:-1])
        mid=np.column_stack((i+.5,j))
        step=np.column_stack((np.where(a[j,i],1,-1),np.zeros_like(i)))
        centres.append(mid[:,::-1] if b else mid)
        steps.append(step[:,::-1] if b else step)
    centre=np.vstack(centres)
    step=np.vstack(steps)
    x,y=centre.T
    valid=(x>=radius+1)&(y>=radius+1)&(x<w-radius-1)&(y<h-radius-1)
    if not valid.all() or not valid.any():
        raise ValueError("No unobstructed margin around this view")
    t=np.arange(-radius,radius+2)-.5
    i,j=(centre[:,None,:]+step[:,None,:]*t[None,:,None]).astype(int).transpose(2,0,1)
    pixels=rgb[j,i].astype('f')
    peaks=np.linalg.norm(np.diff(pixels,axis=1),axis=2)
    k=peaks.argmax(axis=1)
    rows=np.arange(len(k))
    strongest=peaks[rows,k]
    across=[]
    for s in (k,k+1):
        px,py=i[rows,s],j[rows,s]
        u,v=step[:,::-1].T
        across.append(.5*np.linalg.norm(rgb[py+v,px+u].astype('f')-rgb[py-v,px-u],axis=1))
    outside=np.median(pixels[:,-3:],axis=1)
    inside=np.median(pixels[:,:3],axis=1)
    contrast=np.linalg.norm(outside-inside,axis=1)
    uniform=np.max(np.linalg.norm(pixels[:,-3:]-outside[:,None,:],axis=2),axis=1)<=10.
    clear=(strongest>=10.)&(contrast>=24.)&(strongest>=np.maximum(*across))&uniform
    clear&=(k>=2)&(k<=2*radius-2)
    return Scans(centre,step,k-radius,clear,outside,inside,radius)
