"""Regularise the interface between conflicting source directions."""
import numpy as np
from support_trial import strength
from base import unit,ramp
from depth.shell.fairing import iterations,smooth
from depth.shell.surface import average,normals
from depth.shell.match import dot
from depth.shell.turns import bends
from depth.shell.safety import safe


def flow(v,t,images,span,*,radius=.044,softness=.89,sweeps=5,conservative=True,
         high=.46,retain=.49,protect=.95,expand=.87,max_speed=.009,**kw):
    g=average(t,len(v))
    k=iterations(v,t,radius*span)
    risk=bends(v,t)<0.
    if not np.any(risk):return np.zeros_like(v),dict(affected=0)
    support=strength(v,t,images,span,g,**kw)
    n=normals(v,t)
    mean=smooth(g,np.float32(n),k)
    curved=1.-np.minimum(1.,np.linalg.norm(mean,axis=1))
    # Drive a field in a geodesic neighbourhood, never across a layer.
    # Large bends in poorly observed material need more correction.
    eye=images[0].camera
    direct=ramp(.23,.72,mean@eye.R[2])*ramp(.3,.72,support)
    thin=ramp(.018,high,curved)
    respond=thin*(1.-protect*direct)*(1.-softness*ramp(.36,.88,support))
    influence=np.float32(smooth(g,np.float32(respond),max(2,k//9)))
    # Full treatment close to singularities.
    sharp=np.zeros(len(v),'f')
    sharp[t[bends(v,t)<.42]]=1.
    for _ in range(4):sharp=np.maximum(sharp,g@sharp)
    influence=np.maximum(influence,smooth(g,sharp,k//12))
    if conservative:
        # Seed at under-resolved bends, then diffuse in arc length, so
        # regions with the same turning radius but adequate tessellation
        # remain untouched. Normalize the small heat seed without a global
        # maximum which would couple independent components.
        seed=np.zeros(len(v),'f')
        seed[t[bends(v,t)<.23]]=1.
        near=smooth(g,seed,k)
        use=ramp(.001,.036,near)*(.36+.64*ramp(.01,.52,influence))
        use=(np.float32(use))*(1.-.6*direct)
        use=smooth(g,use,max(2,k//10))
    else:
        use=ramp(.01,.52,influence)
    # Integrate short steps. A single long proposal can invert at a fold,
    # causing an orientation guard to shorten the whole neighbourhood.
    x=v.copy()
    history=[]
    for i in range(sweeps):
        nf=normals(x,t)
        steps=max(3,k//sweeps)
        center=smooth(g,np.float32(x),steps)
        wind=smooth(g,np.float32(nf),steps)
        # Work on an inward parallel surface. The return to its exterior
        # gives a rounded profile with less contraction on a narrow ridge.
        change=center-x
        change-=retain*smooth(g, np.float32(change),steps)
        axis=unit(wind)
        turn=1.-np.linalg.norm(wind,axis=1)
        change+=axis*(turn*span*radius*expand/np.sqrt(sweeps))[:,None]
        change*=use[:,None]/np.sqrt(1.+np.sum(change**2,axis=1,keepdims=True)/(max_speed*span)**2)
        x,log=safe(x,t,change)
        history.append([log['orientation'],log['initialContacts']])
    seed=np.zeros(len(v),'f')
    seed[t[risk]]=1.
    heat=smooth(g,seed,iterations(v,t,.04*span))
    weight=ramp(.0004,.012,heat)
    return weight[:,None]*(x-v),dict(active=int((weight>0).sum()),prior=int(risk.sum()),passes=history)

