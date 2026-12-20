"""Sample a smooth surface while retaining local bulk on thin structures.

Curvature flow of a binary field shrinks every convex feature. At each
iteration estimate material lost in the neighbourhood of each grid point
and the sensitivity of that volume to a small change of isovalue. Retain
only the scale of the feature, not the original sharp transitions.
"""

import numpy as np
from scipy import ndimage as ndi

from depth.shell.solid import density, fill_hidden
from depth.shell.surface import exterior, topology, redistribute
from depth.shell.hollow import carve


def local_level(occ, sigma, *, radius=2.7, strength=.92, limit=.19, passes=2):
    if (sigma<=0 or radius<1 or not 0<=strength<=1 or not 0<=limit<.5
        or not 0<=passes<=8 or occ.ndim!=3):
        raise ValueError("Invalid volume control")
    field=ndi.gaussian_filter(np.float32(occ),sigma,mode='constant')
    # A finite transition width makes a subpixel volume differentiable.
    slope=2.5*sigma
    offset=np.zeros_like(field)
    def average(a):
        return ndi.gaussian_filter(a,radius*sigma,mode='constant')
    for _ in range(passes):
        occupancy=(field+offset-.5)*slope+.5
        err=average(occ-np.clip(occupancy,0.,1.))
        derivative=slope*average(np.float32((occupancy<1.) & (occupancy>0.)))
        offset+=strength*err/np.maximum(.05,derivative)
        np.clip(offset,-limit,limit,out=offset)
    return .5-field-offset


def condition(v,t,images,span,*,pitch=.021,sigma=.038,samples=2,clearance=1,
              carving=None,**kw):
    if min(pitch,sigma,span)<=0:
        raise ValueError('Invalid reconstruction scale')
    step=pitch*span
    bw=sigma/pitch
    occ,origin=density(v,t,step,int(np.ceil(5*bw))+2,samples=samples)
    initial=occ.sum(dtype=float)*step**3
    if carving:
        target,audit=carve(occ,origin,step,v,t,images,span,**carving)
    else:
        target,audit=occ,{}
    rejects=[]
    for factor in ([1.,.5,0.] if audit else [0.]):
        use=occ+factor*(target-occ) if factor else occ.copy()
        if clearance:use,_=fill_hidden(use,.5,clearance)
        sdf=local_level(use,bw,**kw)
        p,f=exterior(sdf,origin,step,blur=0.,close=0,pairs=3)
        p=redistribute(p,f,passes=4,amount=.42,shrink=.14)
        info=topology(p,f)
        if info['closed'] and info['euler']==2 and info['degenerate']==0:
            return p,f,dict(initial=float(initial),result=info,carving=audit,
                            acceptedFraction=factor,rejected=rejects)
        rejects.append(info)
    raise ValueError(f'Cannot preserve exterior topology {rejects}')

