"""Smooth the neck transition by surface distance, keeping the cranium rigid."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from base import triangles,ramp
from conform import islands
from .verify import POSES


def matrices(p,t):
    a,b,c=p[t].transpose(1,0,2)
    area=np.maximum(np.linalg.norm(np.cross(b-a,c-a),axis=1)*.5,1e-8)
    mass=np.bincount(t.ravel(),np.repeat(area/3,3),minlength=len(p))
    i,j=t.ravel(),np.roll(t,-1,1).ravel()
    length2=np.sum((p[i]-p[j])**2,axis=1)
    coeff=np.repeat(area/3,3)/np.maximum(length2,1.e-6)
    K=sparse.csr_matrix((coeff,(i,j)),shape=(len(p),len(p)))
    K=K+K.T
    return mass,sparse.diags(K.sum(0).A1)-K


def strain(p,t,joints,w):
    """Test both principal stretches of each posed triangle, not just its area."""
    def metric(x):
        a,b,c=x[t].transpose(1,0,2)
        u,v=b-a,c-a
        return (u*u).sum(1),(v*v).sum(1),(u*v).sum(1)
    h,n=[list(joints).index(k) for k in ('Head','Neck')]
    a,b,c=metric(p)
    det=np.maximum(a*b-c*c,1e-10)
    ratios=[]
    for angles in list(POSES.values())[1:]:
        def pose(key,frac,v):
            center=joints[key][0]*100
            R=Rotation.from_euler('YXZ',np.array(angles)*frac,degrees=True).as_matrix()
            return (v-center)@R.T+center
        head=pose('Neck',.38,pose('Head',.62,p))
        neck=pose('Neck',.38,p)
        e,f,g=metric(p+(head-p)*w[:,h,None]+(neck-p)*w[:,n,None])
        trace=(a*f+b*e-2*c*g)/det
        prod=(e*f-g*g)/det
        upper=(trace+np.sqrt(np.maximum(trace*trace-4*prod,0)))*.5
        ratios.append(np.sqrt(np.maximum(upper,upper/np.maximum(prod,1e-9))))
    return float(np.max(ratios))


def neck(body,joints,weights):
    f,_,tag=islands()
    span=np.linalg.norm(joints['Head'][0]-joints['Neck'][0])*100
    pivot=joints['Neck'][0]*100
    h=body[:,1]-pivot[1]
    near=(h>-.98*span)&(h<2.1*span)&(abs(body[:,0])<1.8*span)
    q=f[near[f].all(1)&np.isin(tag,[0,2])]
    ids,t=np.unique(triangles(q),return_inverse=True)
    t=t.reshape(-1,3)
    p=body[ids]
    mass,K=matrices(p,t)
    w=weights[ids]
    w=w/np.maximum(w.sum(1,keepdims=True),1.e-9)
    active=w.sum(0)>0
    # The oral region and face belong to the head joint. Restrict changes
    # to the original blend zone and keep the shoulder boundary stationary.
    head=list(joints).index('Head')
    extent=ramp(-.88,-.25,h[ids]/span)*ramp(1.7,1.,abs(p[:,0])/span)
    rigid=ramp(.72,1.0,w[:,head])
    blend=extent*(1-rigid)
    base=w.copy()
    base*=1-rigid[:,None]
    base[:,head]+=rigid
    best,solution=np.inf,w
    scores=[]
    for rate in (0.,.125,.25,.5):
        val=base.copy()
        if rate:
            smoothed=spsolve((sparse.diags(mass)+((rate*span)**2)*K).tocsc(),mass[:,None]*base[:,active])
            val[:,active]+=blend[:,None]*(smoothed-base[:,active])
        penalty=strain(p,t,joints,val)
        # Preserve joint locality when two solutions are similarly smooth.
        deviation=np.sqrt(np.average(np.sum((val-w)**2,axis=1),weights=mass))
        score=np.log(penalty)+deviation
        scores.append(dict(scale=rate,maxStretch=penalty,change=float(deviation)))
        if score<best:
            best,solution,selected=score,val,rate
    out=weights.copy()
    out[ids]=solution
    return out,dict(selected=selected,candidates=scores)
