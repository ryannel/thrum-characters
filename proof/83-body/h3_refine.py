"""Finer sampling of existing full-body fields around the head and feet."""
from dataclasses import replace
import numpy as np
from depth.shell import surface,normal_fit
from sculpt.surface import Surface


def split(v,t,active):
    """Split only edges incident on active vertices with conforming neighbours.

    Fully split triangles use the head study midpoint rule. One selected
    corner requires a transition quad on its opposite side. There is no
    attachment seam, duplicated edge, or topology change.
    """
    if active.shape!=(len(v),) or active.dtype!=bool or not np.any(active):
        raise ValueError("Check detail region")
    mode = active[t]
    count = mode.sum(axis=1)
    whole = t[count>=2]
    transition = t[count==1]
    vertex_ids = np.argmax(mode[count==1],axis=1)
    transition = transition[np.arange(len(transition))[:,None],
                            (vertex_ids[:,None]+np.arange(3))%3]
    edges = np.vstack([whole[:,[0,1]],whole[:,[1,2]],whole[:,[2,0]],
                       transition[:,[0,1]],transition[:,[2,0]]])
    a,b = edges.astype(np.int64).T
    e,ids = np.unique(np.minimum(a,b)*len(v)+np.maximum(a,b),return_inverse=True)
    mid = .5*(v[e//len(v)]+v[e%len(v)])
    ids = ids.astype('i')+len(v)
    i,j,k = ids[:3*len(whole)].reshape(3,len(whole))
    a,b,c = whole.T
    sub = [t[count==0],np.c_[a,i,k],np.c_[b,j,i],np.c_[c,k,j],np.c_[i,j,k]]
    i,k = ids[3*len(whole):].reshape(2,len(transition))
    a,b,c = transition.T
    xy = np.vstack((v,mid))
    short = np.sum((xy[i]-v[c])**2,axis=1)<np.sum((xy[k]-v[b])**2,axis=1)
    sub += [np.c_[a,i,k],np.c_[i,b,np.where(short,c,k)],np.c_[np.where(short,i,b),c,k]]
    return xy,np.vstack(sub).astype('i')


def weight(v,height):
    # Heights are relative to the upright camera origin at half stature.
    y=v[:,1]/height
    linear=np.maximum((y-.29)/.055,(-y-.35)/.05)
    t=np.clip(linear,0.,1.)
    return t*t*(3.-2.*t)


def detail(model,exposures,height,step,levels):
    """Keep the original triangles outside the local support."""
    if not 1<=levels<=3:
        raise ValueError("Choose one to three refinement levels")
    v,t=model.xyz.astype('f'),model.faces
    targets=[replace(e,gain=e.gain*(4. if i==0 else 1.)) for i,e in enumerate(exposures)]
    stats=[]
    for level in range(levels):
        v,t = split(v,t,weight(v,height)>.001)
        step*=.5
        w=weight(v,height)[:,None]
        candidate=surface.redistribute(v,t,passes=3,shrink=.04)
        v=normal_fit.guarded_update(v,t,(candidate-v)*w)
        trial=normal_fit.refine(v.copy(),t,targets,.26,step,falloff=.045,
                                steps=2,power=9,smooth=5,bias=.045,slope=1.)
        delta=(trial-v)*w
        after=normal_fit.guarded_update(v,t,delta)
        measure=np.linalg.norm((after-v)[w[:,0]>.05],axis=1)
        stats.append(dict(level=level+1,vertices=len(v),active=len(measure),pitch=step,
                          p95=float(np.percentile(measure,95)),maximum=float(measure.max())))
        v=after
    return Surface(v.astype('f').astype(float),t,np.zeros(len(v),'f')),stats
