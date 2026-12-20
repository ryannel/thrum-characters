"""Close residual gaps at the actual visible wet line after subdivision."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import ramp
from raster import raster

# Ordered left to right, ending in the commissures.
UPPER=[61,78,191,80,81,82,13,312,311,310,415,308,291]
LOWER=[61,78,95,88,178,87,14,317,402,318,324,308,291]


def measure(v,t,p,span):
    """Sample lines of sight through the lips, excluding the deep lining.
    The gap can be open even when the cage's lip controls coincide."""
    left,right=p[[61,291],0]
    middle=np.mean(p[[13,14],1])
    width=right-left
    if not width>0:
        raise ValueError('Reversed mouth landmarks')
    count=512
    x=np.linspace(left,right,count)
    def line(points):
        order=np.argsort(points[:,0])
        return np.interp(x,points[order,0],points[order,1])
    upper,lower=(line(p[ids]) for ids in (UPPER,LOWER))
    goal=(upper+lower)*.5
    gap=np.maximum(upper-lower,0.)
    # Approximately 0.06 mm per scanline. The geometric test is in
    # eye-relative model coordinates and independent of image size.
    px=1024/span
    h=round(px*span*.42)
    pos=(v-[left,middle,0])*[(count-1)/width,-px,1]+[0,h/2,0]
    z=raster(pos,t,count,h)[2]
    y=middle+(h/2-np.arange(h))/px
    near=abs(y[:,None]-goal)<span*.085
    hole=(z<-.54*span)&near
    height=hole.sum(0)/px
    middle=np.divide(y@hole,np.maximum(1,hole.sum(0)))
    use=(height>0)&(height<.13*span)
    radius=.017*span*(count-1)/width
    def smooth(signal):
        return gaussian_filter1d(signal,radius)
    strength=smooth(use.astype(float))
    offset=smooth(np.where(use,goal-middle,0))/np.maximum(.05,strength)
    # Do not impose a seal on a measured open mouth. Preserve finite
    # separation even when the capture reports coincident contours.
    size=smooth(height)
    desired=np.maximum(gap,.0022*span)
    reduction=np.maximum(0,size-desired)
    weight=ramp(.1,.85,strength)*ramp(0,.1,np.minimum(x-left,right-x)/width)
    metrics=dict(meanGapMm=float(height.mean()),observedMm=float(gap.mean()),
                 meanErrorMm=float(np.mean(abs(gap-height))),
                 p90GapMm=float(np.percentile(height,90)))
    return (x,goal-offset,offset,size,reduction,weight),metrics


def closure(v,t,p,span):
    (grid,centerline,offset,opening,reduce,weight),metrics=measure(v,t,p,span)
    x,y,z=v.T
    center,shift,h,reduction,w=[np.interp(x,grid,c) for c in (centerline,offset,opening,reduce,weight)]
    dist=y-center
    # Move both linings together, monotonically in y. Limit compression
    # to the empty part of the fissure and fade through adjacent tissue.
    block=np.clip(dist/np.maximum(h,.001),-.5,.5)*np.minimum(.88*h,reduction)
    w*=ramp(.185,.044,abs(dist)/span)*ramp(-.74,-.30,z/span)
    d=np.zeros_like(v)
    d[:,1]=w*(np.clip(shift,-span*.023,span*.023)-block)
    return d,metrics
