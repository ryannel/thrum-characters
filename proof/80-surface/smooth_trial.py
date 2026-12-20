"""Estimate which curvatures can be removed with no loss of measured structure."""
import numpy as np
from base import unit,ramp
from depth.shell.fairing import smooth,iterations
from depth.shell.surface import average,normals
from depth.shell.evidence import check
from depth.shell.safety import safe


def relax(v,t,images,span,*,radius=.028,retain=.79,go=.1,stop=.56,max_shift=.042,
          hold=.15,**options):
    g=average(t,len(v))
    k=iterations(v,t,radius*span)
    q=np.float32(v)
    # First remove only short wavelengths. The second difference preserves
    # low frequencies including the width of a near-cylinder.
    z=smooth(g,q,k)
    step=z-q
    step-=retain*smooth(g,step,k)
    limit=max_shift*span
    step/=np.sqrt(1.+np.sum(step*step,axis=1,keepdims=True)/(limit*limit))
    end,guard=safe(v,t,step)
    delta=end-v
    back,report=check(end,v,t,images,span,**dict(dict(
        pitch=.0058,radius=.022,scale=.033,detail=2.4,depth=.145,
        band=.088,outline=2.4,anchor=2.8,confirm=True,settle=.23),**options))
    # Work in the same coefficient for all cameras. Stop before touching
    # a well-supported ridge. Regions with no evidence tend to the fair shape.
    w=np.einsum('ij,ij->i',back,delta)/np.maximum(1.e-12,np.sum(delta**2,axis=1))
    fade=ramp(go,stop,w)
    result=(1.-hold)*smooth(g,fade,max(2,k//8))+hold*fade
    return delta*result[:,None],dict(steps=k,guard=guard,mean=np.round(result.mean(),4),active=int((result>.5).sum()))

