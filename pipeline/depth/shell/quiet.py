"""Audit medium-scale dents without identifying anatomical regions.

All selection is made on the input. Coverage includes rays without geometry.
The scalar is the angular equivalent of the change in inclination relative
to the local slope. A rigid camera tilt is not a local wrinkle.
"""
import cv2
import numpy as np
from .screen import lowpass
from base import unit


def bands(target,actual,domain,seen,span_px,*,lo=.035,hi=.173):
    if not 0<lo<hi or not span_px>0:
        raise ValueError('Invalid feature scale')
    ok=seen&domain
    def band(n,mask):
        return unit(lowpass(n,mask,lo*span_px))-unit(lowpass(n,mask,hi*span_px))
    change=band(target,domain)
    def energy(x,mask):
        return cv2.GaussianBlur(np.where(mask,np.sum(x*x,axis=2),0.).astype('f'),
                                (0,0),lo*span_px)
    contrast=energy(change,domain)
    enough=cv2.GaussianBlur(np.float32(domain),(0,0),hi*span_px)
    clear=domain&(target[...,2]>.5)&(enough>.84)
    if not clear.any():
        return dict(count=0),np.zeros_like(contrast)
    # Choose the quietest half solely by observed change of inclination.
    reference=clear&(contrast<=np.median(contrast[clear]))
    valid=reference&seen
    d=band(actual,ok)-band(target,ok)
    field=np.degrees(2.*np.arcsin(np.minimum(.5*np.linalg.norm(d,axis=2),1.)))
    field=np.where(valid,field,0.)
    result=dict(count=int(reference.sum()),covered=int(valid.sum()),
                coverage=float(valid.sum()/reference.sum()))
    if valid.any():
        py,px=np.unravel_index(field.argmax(),field.shape)
        result.update(median=float(np.median(field[valid])),
                      p95=float(np.percentile(field[valid],95)),
                      peak=float(field[py,px]),at=[int(px),int(py)])
    return result,field


def inspect(target,actual,domain,seen,span_px,*,samples=96):
    """Fixed input selection for broad shape, on a physical sampling grid.

    Compare slopes rather than absolute tilt. Use only fully supported
    cells. A missing model sample never removes a reference cell.
    Coordinates for review are returned in native image pixels.
    """
    from ..inspection import peaks
    if samples<8 or span_px<=0:
        raise ValueError('Insufficient angular samples')
    h,w=domain.shape
    scale=min(1.,samples/span_px)
    size=tuple(np.maximum(3,np.rint([w*scale,h*scale])).astype(int))
    def reduce(x):
        return cv2.resize(np.float32(x),size,interpolation=cv2.INTER_AREA)
    use=reduce(domain)>.999
    ok=reduce(seen)>.999
    def normal(n,mask):
        return unit(reduce(np.where(mask[:,:,None],n,0.)))
    pitch=scale*span_px
    report,field=bands(normal(target,domain),normal(actual,seen&domain),use,ok,pitch)
    report.update(samplesPerSpan=pitch,scalesSpan=[.035,.173],size=[int(k) for k in size])
    items=[]
    radius=max(1,int(round(.16*pitch)))
    for x,y in peaks(field,field>0.,radius,count=8):
        x1,y1=max(0,x-radius),max(0,y-radius)
        x2,y2=min(size[0],x+radius+1),min(size[1],y+radius+1)
        a,b=int(x1*w/size[0]),int(y1*h/size[1])
        c,d=int(np.ceil(x2*w/size[0])),int(np.ceil(y2*h/size[1]))
        local=np.s_[b:d,a:c]
        items.append(dict(box=[a,b,c-a,d-b],missed=int((domain[local]&~seen[local]).sum()),
                          spill=int((~domain[local]&seen[local]).sum()),
                          bend=float(field[y1:y2,x1:x2].max())))
    return report,items

