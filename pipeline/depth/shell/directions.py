"""Integrate directional evidence on a single, evenly sampled exterior.

Select sensors by a low-frequency estimate of which way a surface patch
faces. Test visibility on the actual fine surface. A sharp fold must not
change which camera observes a whole patch simply by rotating its tangent.
"""
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from base import unit,ramp
from raster import sample
from .condition import diffuse
from .surface import normals,average
from .normal_fit import scalar,observations,elements
from ..registration import distance


def integrate(v,t,images,span,*,pitch=.008,reach=.08,power=12.,authority=3.,window=.175,
              smoothing=4,margin=.13,depth=.04,floor=.009,mix=1.,bound=.055,
              rigidity=.035,iterations=100,guide_field=None):
    v=np.float32(v)
    g=average(t,len(v))
    n=normals(v,t)
    guide=unit(diffuse(g,n,smoothing))
    area=0.
    for block in range(0,len(t),120000):
        p,q,r=v[t[block:block+120000].T]
        area+=float(np.linalg.norm(np.cross(q-p,r-p),axis=1).sum())*.5
    scale=area/len(v)
    if guide_field is None:
        # Mean diffusion variance per axis for a quasi-uniform surface.
        span_passes=int(np.clip(round(2.*(window*span)**2/scale),2,700))
        broad=unit(diffuse(g,n,span_passes))
    else:
        broad=guide_field
    weight=np.zeros(len(v),'f')
    total=np.zeros_like(n)
    point=np.zeros_like(weight)
    peak=np.zeros_like(weight)
    owner=np.full(len(v),-1,'i')
    for index,ids,w,d,dz in observations(v,t,images,broad,n,pitch*span,span,power=power):
        e=images[index]
        if index==0:w*=authority
        if margin>0.:
            mask=e.domain
            ratio=min(1.,1./(span*pitch*e.camera.scale))
            shape=np.maximum(3,np.rint(np.array(mask.shape[::-1])*ratio)).astype(int)
            image=cv2.resize(np.float32(mask),tuple(shape),interpolation=cv2.INTER_AREA)
            sdf=distance(image>.5)
            coord=(e.camera.project(v[ids])[:,:2]+.5)*ratio-.5
            w*=ramp(.0,margin,sample(sdf,np.float32(coord))/(span*e.camera.scale*ratio))
        cos=scalar(guide[ids],d)
        w*=ramp(-.52,.46,cos)
        weight[ids]+=w
        total[ids]+=w[:,None]*d
        point[ids]+=w*dz
        wins=w>peak[ids]
        owner[ids[wins]]=index
        peak[ids]=np.maximum(peak[ids],w)
    mass=np.maximum(weight+floor,1.e-9)
    target=unit(n+(unit(total)-n)*(mix*weight/mass)[:,None])
    system,rhs,diag=elements(v,t,guide,target,reach*span)
    h=bound*span
    screen=rigidity+floor/mass
    base=system+sparse.diags(diag*screen,format='csr')
    goal=rhs+diag*depth*np.clip(point/mass,-h,h)
    M=sparse.diags(1./np.maximum(1.e-10,base.diagonal()),format='csr')
    step,code=cg(base,goal,M=M,rtol=.0004,maxiter=iterations)
    if code<0 or not np.isfinite(step).all():
        raise ValueError('Unstable directional solve')
    error=float(np.linalg.norm(base@step-goal)/(np.linalg.norm(goal)+1.e-12))
    delta=h*np.tanh(step/h)
    stats=dict(residual=error,converged=bool(code==0),owners={e.name:int((owner==i).sum()) for i,e in enumerate(images)},
               unobserved=int((owner<0).sum()),area=area,
               dominant=float(np.median(peak/mass)))
    return delta[:,None]*guide,stats
