"""Prevent local turn-overs and self contacts during an exterior update."""
import numpy as np
from scipy.spatial import cKDTree
from swept import contacts
from .surface import average
from .normal_fit import guarded_update, scalar


def folded(v,q,t):
    """Signed area in the plane of the prior triangle."""
    hit=np.zeros(len(t),bool)
    for i in range(0,len(t),120000):
        tri=t[i:i+120000]
        a,b,c=v[tri.T]
        p,r,s=q[tri.T]
        old=np.cross(b-a,c-a)
        new=np.cross(r-p,s-p)
        hit[i:i+len(tri)]=scalar(old,new)<=.11*scalar(old,old)
    return hit


def local_support(v,t,mask,step):
    """Include every face that might meet a vertex-adjacent moving face.

    Any contact has a vertex on either side at most the initial longest
    edge plus the largest step from the contact. This bound is valid for
    every point on a triangle, since it is a convex combination. Use the
    whole graph for large supports or poorly conditioned triangles.
    """
    if mask.sum()>.15*len(v):return t
    radius=2.*(step+np.max(np.linalg.norm(v[t[:,0]]-v[t[:,1]],axis=1)))
    for k in (1,2):
        radius=max(radius,2.*(step+np.max(np.linalg.norm(v[t[:,k]]-v[t[:,(k+1)%3]],axis=1))))
    near=cKDTree(v[mask]).query(v,distance_upper_bound=radius*1.025)[0]
    return t[np.isfinite(near)[t].any(1)]


def storage_clearance(v):
    """Cover single-precision rounding in model and export coordinates."""
    return float(8*np.finfo(np.float32).eps*max(np.ptp(v,axis=0).max(),np.abs(v).max()))


def safe(v,t,move):
    """Keep earlier geometry where a proposed change crosses another layer."""
    initial=guarded_update(v,t,move)
    delta=initial-v
    maximum=np.linalg.norm(delta,axis=1).max()
    clearance=storage_clearance(initial)
    def collisions(q,f):
        if not len(f):return np.empty((0,3),'i')
        where=contacts([q],f,[[0,0]],margin=clearance)[0]
        return f[where]
    first=collisions(initial,t)
    stats=dict(orientation=int((np.linalg.norm(move-delta,axis=1)>1.e-6).sum()),
               initialContacts=len(first),passes=0,clearance=clearance)
    if not len(first):return initial,stats
    g=average(t,len(v))
    support=np.zeros(len(v),bool)
    bad=first
    for attempt in range(10):
        support[bad.ravel()]=True
        falloff=np.float32(support)
        for _ in range(6):
            falloff=.45*falloff+.55*(g@falloff)
            falloff[support]=1.
        falloff=np.sqrt(falloff)
        local=local_support(v,t,falloff>0.,maximum)
        stats.update(passes=attempt+1,affected=int((falloff>0.).sum()),localFaces=len(local))
        def evaluate(strength):
            q=initial-(falloff*strength)[:,None]*delta
            return q,np.vstack((local[folded(v,q,local)],collisions(q,local)))
        base,bad=evaluate(1.)
        if not len(bad):
            # Recover a safe fraction. Recompute lengths and contacts at
            # every trial, keeping the last verified proposal for fallback.
            low,high=0.,1.
            for _ in range(4):
                mid=.5*(low+high)
                trial,hits=evaluate(mid)
                if len(hits):
                    low=mid
                else:
                    high=mid
                    base=trial
            stats['recovered']=1.-high
            return base,stats
    # On a narrow fold, fixing one side while continuing the full rigid
    # displacement next to it can itself create a fold. A uniform reduction
    # preserves spatial coherence. Keep the same full-mesh checks.
    for divisor in (2,4,8,16,32,64,128,256):
        trial=v+delta/divisor
        if not np.any(folded(v,trial,t)) and not len(collisions(trial,t)):
            return trial,dict(**stats,uniformFraction=1./divisor)
    if np.any(folded(v,v,t)) or len(collisions(v,t)):
        raise ValueError('Unsafe input to a connected correction')
    return v,dict(**stats,uniformFraction=0.)
