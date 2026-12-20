"""Dense, scale-aware correspondences between a rendered and a measured surface.

The sensor is immutable. A match can provide either a bounded 3D correction
to the fit or a UV sample for appearance. Never apply it to a score.
"""
import cv2
import numpy as np
from base import unit, ramp
from raster import interp
from ..section import raster_camera


def grid(shape):
    return np.indices(shape[:2],dtype='f')[::-1].transpose(1,2,0).copy()


def blur(v,sigma):
    return cv2.GaussianBlur(v,(0,0),sigma,borderType=cv2.BORDER_REPLICATE)


def pull(image,coords):
    return cv2.remap(image,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def dot(a,b):
    return np.einsum('ijk,ijk->ij',a,b)


def gradients(x):
    return tuple(cv2.Sobel(x,cv2.CV_32F,i,1-i,scale=.125,borderType=cv2.BORDER_REPLICATE)
                 for i in (1,0))


def jacobian(flow):
    u,v=gradients(flow)
    return (1.+u[:,:,0])*(1.+v[:,:,1])-u[:,:,1]*v[:,:,0]


def raster_normals(cam,size,v,t,n,*,exterior_only=False):
    """Render the outermost layer of the supplied mesh, in camera coordinates."""
    hit,bar,z=raster_camera(cam,cam.project(v).astype('f'),t,*size,exterior_only=exterior_only)
    seen=hit>=0
    q=np.zeros((*hit.shape,3),'f')
    q[seen]=unit(interp(np.float32(n@cam.R.T),t,hit[seen],bar[seen]))
    return q,seen,z


def surface(normals,mask):
    """A signed unit-vector signal and the actual sensor support."""
    return np.dstack((np.where(mask[:,:,None],normals,0.),mask*.65)).astype('f')


def pyramid(signal,span_px,coarse):
    levels=[signal]
    while span_px>coarse and min(signal.shape[:2])>=32:
        signal=cv2.pyrDown(signal)
        levels.append(signal)
        span_px*=.5
    return levels


def refine(a,b,flow,span_px,*,iterations,reach,window):
    """Windowed robust Gauss-Newton. Regularise the field between iterations.

    The symmetric image derivative is well conditioned near silhouettes.
    Correspondence does not add layer visibility. Keep an elastic map with
    finite support even at a depth discontinuity.
    """
    base=grid(a.shape)
    ax,ay=gradients(a)
    bx,by=gradients(b)
    limit=max(1.,reach*span_px)
    for _ in range(iterations):
        xy=base+flow
        delta=a-pull(b,xy)
        dx=.5*(ax+pull(bx,xy))
        dy=.5*(ay+pull(by,xy))
        w=1./np.sqrt(1.+dot(delta,delta)/.24)
        def mean(v):
            return blur(w*v,window)
        xx,yy,xy=mean(dot(dx,dx)),mean(dot(dy,dy)),mean(dot(dx,dy))
        u,v=mean(dot(dx,delta)),mean(dot(dy,delta))
        # Flat patches offer no reliable update. Let surrounding matches
        # and a weak prior against unobserved translation determine them.
        floor=.00085+.024*(xx+yy)
        xx+=floor
        yy+=floor
        det=xx*yy-xy*xy
        step=np.stack([(yy*u-xy*v)/det,(xx*v-xy*u)/det],axis=2)
        step/=np.sqrt(1.+dot(step,step))[:,:,None]
        step=blur(step,window*.8)
        move=flow+.83*step
        move*=np.minimum(1.,limit/np.sqrt(1.e-8+dot(move,move)))[:,:,None]
        flow=blur(move,window*.46)
    return flow


def bounded(flow,maximum=.64):
    """Keep the pigment map one-to-one even on the cell edges.

    For a bilinear interpolant each Jacobian column is a convex combination
    of neighbouring edge differences. Bounding both by c < 1/sqrt(2) gives
    a displacement Lipschitz constant below one. Positions can translate
    freely. Only the variation of translation is limited.
    """
    if not 0<maximum<2**-.5 or not np.isfinite(flow).all():
        raise ValueError('Expected finite displacements and a contraction')
    out=flow.copy()
    for i in range(25):
        def change(axis):
            d=np.diff(out,axis=axis,append=np.take(out,[-1],axis=axis))
            return dot(d,d)
        edge=np.maximum(change(0),change(1))
        worst=float(edge.max())
        if worst<=maximum**2:
            return out
        if i==24:
            return out*np.float32(maximum/np.sqrt(worst+1.e-7))
        k=1+int(np.floor(i/4))
        amount=cv2.dilate(ramp(.73*maximum**2,.98*maximum**2,edge),
                          np.ones((k*4+1,k*4+1),'uint8'))
        gate=blur(amount,1.35*k)
        out+=(blur(out,k*.90)-out)*gate[:,:,None]
    return out


def match(a,b,span_px,*,reach=.195,iterations=5,window=1.6,coarse=24.):
    if (a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=4 or not np.isfinite(span_px)
            or not span_px>0 or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('Expected finite camera fields with equal resolution and positive scale')
    levels=pyramid(a,span_px,coarse)
    targets=pyramid(b,span_px,coarse)
    flow=None
    for i in reversed(range(len(levels))):
        x,y=levels[i],targets[i]
        h,w=x.shape[:2]
        if flow is None:
            flow=np.zeros((h,w,2),'f')
        else:
            flow=2*cv2.pyrUp(flow,dstsize=(w,h))
        flow=refine(x,y,flow,span_px/2**i,iterations=iterations,reach=reach,window=window)
        flow=bounded(flow)
    return flow


def features(model,seen,reference,support,span_px,*,check=True,**kw):
    """Find correspondences, with an independent reverse visibility check."""
    a=surface(model,seen)
    b=surface(reference,support)
    flow=match(a,b,span_px,**kw)
    dest=grid(a.shape)+flow
    reverse=np.zeros_like(flow)
    if check:
        reverse=flow+pull(match(b,a,span_px,**kw),dest)
    moved=pull(b,dest)
    before=np.sqrt(dot(a-b,a-b))
    after=np.sqrt(dot(a-moved,a-moved))
    # Confidence is the minimum evidence of visibility, round-trip
    # consistency and surface agreement. Following a strong contour in
    # the wrong direction should not move an ordinary interior vertex.
    cycle=np.sqrt(dot(reverse,reverse))
    det=jacobian(flow)
    confidence=ramp(.34,.59,moved[:,:,3])*ramp(.82,.24,after)
    confidence*=ramp(.095,.018,cycle/span_px)*ramp(.01,.25,det)*ramp(5.,2.8,det)
    confidence*=ramp(.34,.03,after-before)
    info={}
    if seen.any():
        mag=np.sqrt(dot(flow,flow))
        info=dict(before=np.percentile(before[seen],[50,95]).tolist(),
                  matched=np.percentile(after[seen],[50,95]).tolist(),
                  travel=np.percentile(mag[seen]/span_px,[50,95]).tolist(),
                  reverse=np.percentile(cycle[seen]/span_px,[50,95]).tolist(),
                  folded=int((seen & (det<=0)).sum()),
                  support=float(confidence[seen].mean()))
    return flow,confidence,info
