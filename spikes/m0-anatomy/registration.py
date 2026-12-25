"""Cross-foundation neutral registration outside the mobile and occluded areas."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from strain import limit
from trial import target,jaw,neutral


def ease(x):
    x=np.clip(x,0.,1.)
    return x*x*(3-2*x)


def normals(v,t):
    a,b,c=v[t].transpose(1,0,2)
    cross=np.cross(b-a,c-a)
    n=np.zeros_like(v)
    np.add.at(n,t,cross[:,None])
    return n/np.linalg.norm(n,axis=1,keepdims=True).clip(min=1e-10)


def relax(v,t):
    # Positive, area-normalised diffusion on each candidate's own spacing.
    a,b,c=v[t].transpose(1,0,2)
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    i,j=t.ravel(),np.roll(t,-1,1).ravel()
    mass=np.bincount(i,area.repeat(3)).clip(min=.06)
    conductance=area.repeat(3)/np.square(v[i]-v[j]).sum(1).clip(min=.20)
    weights=sparse.csr_matrix((conductance,(i,j)),shape=(len(v),)*2)
    weights=weights+weights.T
    lap=sparse.diags(weights.sum(1).A.ravel())-weights
    return mass,lap


def field(model):
    import bpy  # noqa: F401
    from mathutils.bvhtree import BVHTree
    ref=target(model.actor)
    a=ref['landmarks']
    v,t=model.rest['Body']
    bv=BVHTree.FromPolygons(ref['vertices'],ref['triangles'],all_triangles=True)
    xm,ym,zm=(v-a['stomion']).T
    x,y,z=v.T
    width=np.linalg.norm(a['left_chelion']-a['right_chelion'])
    # Speech or the lid margin must not be justified by correspondences on
    # someone else's oral aperture. Freeze both margins and deep lining.
    lip=ease((np.hypot(xm/(width*.59),zm/12.)-1.)/.86)
    front=ease((46-ym)/26)
    jaw=ease((z-a['menton'][2]+14)/24)
    mask=ease((86-y)/35)*jaw*lip
    mask*=1-(1-front)*ease((45-abs(x))/16)*ease((49-abs(zm))/24)
    # A coronal nearest-point search behind the nose can select the opposite
    # wall of the mouth. Screen out both internal cavities together.
    mask*=1-ease((ym+1)/10)*ease((36-abs(xm))/16)*ease((58-abs(zm-12))/20)
    mask*=ease((75-abs(x))/18)
    for p in model.eyes.values():
        mask*=ease((np.linalg.norm((v-p)/[20,27,12],axis=1)-1)/.70)
    mask*=ease((z+125)/22)
    for channel in ("blink","seal","ff"):
        pairs,mass=model.contact(neutral(**{channel:1.}))
        fixed=np.asarray(pairs).reshape(-1,4)[:,:3].astype(int).ravel()
        mask[fixed]=0
        mask[mass==0]=0
    if hasattr(model,'source_indices'):
        mask[model.source_indices<0]=0
    if hasattr(model,'lining_ids'):
        mask[model.lining_ids]=0
    i=np.flatnonzero(mask>0.)
    mass,lap=relax(v,t)
    curr=v.copy()
    errors=[]
    for length in (7.,5.,4.,0.):
        n=normals(curr,t)[i]
        hits=[bv.find_nearest(point) for point in curr[i]]
        points=np.asarray([h[0] for h in hits])
        surface=np.asarray([h[1] for h in hits])
        delta=points-curr[i]
        conf=ease(((n*surface).sum(1)-.25)/.55)*ease((18-np.linalg.norm(delta,axis=1))/10)
        w=mask[i]*conf
        errors.append(np.sqrt(np.average(np.square(delta).sum(1),weights=w*mass[i])))
        if not length:break
        diff=np.zeros_like(curr)
        diff[i]=delta*conf[:,None]
        raw=spsolve(sparse.diags(mass)+length**2*lap,mass[:,None]*diff)
        move=raw*(.92*mask[:,None])
        candidate=curr+move-v
        candidate*=np.minimum(1,8./np.linalg.norm(candidate,axis=1).clip(min=1e-7))[:,None]
        curr=limit(v,v+candidate,t,mass=mask,steps=80)
    return curr-v,dict(rms_mm=errors,peak_mm=np.linalg.norm(curr-v,axis=1).max(),affected=len(i))


class Registered:
    """Transport a neutral displacement through the same two-bone skin map."""
    def __init__(self,model):
        self.original=model
        self.delta,self.registration=field(model)
        v,t=model.rest['Body']
        self.rest=dict(model.rest,Body=(v+self.delta,t))

    def __getattr__(self,key):
        return getattr(self.original,key)

    def pose(self,c):
        p=self.original.pose(c)
        r,_=jaw(c,self.pivot)
        w=self.jaw_weights['Body'][:,None]
        p['Body']+=self.delta+w*(self.delta@(r-np.eye(3)).T)
        return p

