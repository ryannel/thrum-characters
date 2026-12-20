"""Integrate measured surface directions on smooth areas of one continuous mesh."""

import numpy as np
from integrate_flow import project
from smooth_evidence import correct as evidence
from surface_limits import pins
from depth.section import raster_camera


def support(v, t, images):
    """Constrain measured widths without fixing arbitrary anatomy.

    The first camera defines two horizontal axes. The closest level
    measurements to both signs of each axis carry hard width constraints.
    Tilted views and obliques contribute soft constraints on the same solve.
    """
    primary = np.zeros(len(v),bool)
    secondary = np.zeros(len(v),"f")
    if len(images)==0:
        return primary,secondary
    root=images[0].camera.R
    look=np.stack([e.camera.R[2] for e in images])
    along=look@root[[0,2]].T
    # Cover both ends of each axis if the best available direction
    # is closer to that axis than to its adjacent 45-degree sample.
    align = np.column_stack([along,-along])
    independent={int(i) for j,i in enumerate(np.argmax(align,axis=0))
                       if align[i,j] >= np.cos(np.pi/8)}
    for k,e in enumerate(images):
        cam=e.camera
        hit,_,_=raster_camera(cam,np.float32(cam.project(v)),t,*e.domain.shape[::-1],exterior_only=True)
        indices=pins(t,hit,e.domain)
        if k in independent:
            primary[indices]=True
        else:
            secondary[indices]+=1.
    return primary,secondary


def correct(v,t,images,span,*,measurement=None, solve=None, gain=1.6, tension=.35):
    """Return a proposal. Regular contact and opening checks still apply."""
    if min(gain,tension)<0:
        raise ValueError("Invalid contour weights")
    fields={}
    _,data=evidence(v,t,images,span,diagnostics=fields,**(measurement or {}))
    if not fields or not np.any(fields['weight']>0):
        return np.zeros_like(v),dict(affected=0)
    fields['weight']=np.minimum(1.,fields['weight']*gain)
    hard,soft=support(v,t,images)
    options=dict(reach=.45,quiet=.16,limit=.40)
    options.update(solve or {})
    move,info=project(v,t,span,fields,pinned=hard,width=soft,tension=tension,**options)
    if np.any(move[hard]):
        raise ValueError("Direct outline moved")
    return move,dict(**info, measured=data['affected'],direct=int(hard.sum()),oblique=int((soft>0).sum()))

