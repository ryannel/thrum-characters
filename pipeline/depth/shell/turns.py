"""Prevent sub-sample returns on a surface with smooth, shared normals."""
import numpy as np
from .surface import normals,average
from .normal_fit import scalar


def bends(x,t):
    """Minimum cosine across the edges of each triangle, in object space."""
    n=normals(x,t)
    out=np.ones(len(t),'f')
    for start in range(0,len(t),120000):
        tri=t[start:start+120000]
        a,b,c=n[tri.T]
        out[start:start+len(tri)]=np.minimum.reduce([scalar(a,b),scalar(b,c),scalar(c,a)])
    return out


def resolve(v,t,*,sweeps=6,spread=3,angle=90.,fraction=.48):
    """Redistribute only a connected neighbourhood of under-resolved bends.

    A pair of adjacent vertex normals pointing to opposite half spaces is
    unsafe for interpolated shading. Relax with a positive heat step, measured
    in edge lengths. No coupling across gaps in the mesh. The caller still
    checks orientation, intersections and the attachment boundary.
    """
    if not (0.<angle<=90. and 0.<fraction<=.5 and sweeps>0 and spread>=0):
        raise ValueError('Invalid mesh conditioning')
    before=bends(v,t)
    mask=before<np.cos(np.radians(angle))
    if not np.any(mask):
        return np.zeros_like(v),dict(affected=0,overturns=0)
    around=average(t,len(v))
    support=np.zeros(len(v),'f')
    support[t[mask].ravel()]=1.
    for _ in range(spread):
        support=np.maximum(support,around@support)
    w=(fraction*np.sqrt(support))[:,None]
    x=v.copy()
    for _ in range(sweeps):
        x+=w*(around@x-x)
    return x-v,dict(affected=int(np.sum(support>0)),overturns=int(mask.sum()))


def limit(v, t, delta, *, angle=76., spread=4):
    """Shorten the proposal around impending creases below sample spacing.

    Penalise only newly steepening turns. Existing creases can straighten.
    A smooth falloff in graph distance also protects unrelated nearby layers.
    The main safety check runs after this limiter.
    """
    if not (0.<angle<=90. and spread>=0):
        raise ValueError('Invalid curvature limit')
    bound=np.cos(np.radians(angle))
    trial=bends(v+delta,t)
    if np.min(trial)>=bound:
        return delta,0
    before=bends(v,t)
    bad=(trial<bound)&(trial<before)
    if not np.any(bad):
        return delta,0
    seed=np.zeros(len(v),'f')
    seed[t[bad].ravel()]=1.
    g=average(t,len(v))
    for _ in range(spread):
        seed=np.maximum(seed,g@seed)
    return delta*(1.-.9*np.sqrt(seed))[:,None],int(bad.sum())

