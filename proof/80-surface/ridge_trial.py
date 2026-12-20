"""Preserve broadside detail while replacing narrow exposed creases by a round-over."""
import numpy as np
from scipy.sparse.csgraph import dijkstra
from base import unit, ramp
from depth.shell.fairing import iterations,smooth
from depth.shell.surface import average,normals
from depth.shell.safety import safe
from depth.shell.normal_fit import scalar
from condition_edges import strength


def soften(v,t,images,span,*,radius=.061,low=.113,high=.33,sweeps=6,sweep=.026,
           retain=.23,expand=.82,hold=.78,limit=.008):
    """Estimate integrated surface turn using two heat radii on the actual mesh.
    No motion in smooth material. Redistribute area on a ridge by compensating
    local mean curvature rather than contracting the full object.
    """
    g=average(t,len(v))
    k=iterations(v,t,radius*span)
    n=normals(v,t)
    mean=smooth(g,np.float32(n),k)
    curved=1.-np.minimum(1.,np.linalg.norm(mean,axis=1))
    risk=ramp(low,high,curved)
    if not risk.any():return np.zeros_like(v),dict(affected=0)
    # Protect a high curvature patch that matches the same turning in the capture.
    support=strength(v,t,images,span,g)
    direct=ramp(.12,.82,mean@images[0].camera.R[2])*ramp(.3,.72,support)
    thin=risk*(1.-hold*direct)*(1.-hold*ramp(.36,.88,support))
    influence=np.float32(smooth(g,np.float32(thin),max(2,k//9)))
    k=iterations(v,t,sweep*span)
    x=v.copy()
    history=[]
    for i in range(sweeps):
        nf=normals(x,t)
        center=smooth(g,np.float32(x),k)
        wind=smooth(g,np.float32(nf),k)
        change=center-x
        change-=retain*smooth(g,np.float32(change),k)
        # Reinflate gently in the local mean direction. Saturate curvature
        # at a half turn, where the normal becomes undefined.
        spread=1.-np.linalg.norm(wind,axis=1)
        change+=wind*(spread*span*sweep*expand)[:,None]
        change*=influence[:,None]/np.hypot(1.,np.linalg.norm(change,axis=1,keepdims=True)/(limit*span))
        x,log=safe(x,t,change)
        history.append([log['orientation'],log['initialContacts']])
    return x-v,dict(active=int((influence>0).sum()),high=int((influence>.5).sum()),passes=history)

