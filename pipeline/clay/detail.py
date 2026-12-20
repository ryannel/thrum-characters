"""Refine the surface in the first subdivision basis. Shared neck vertices are never split."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from base import unit,normals,ramp,triangles,catmull
from conform import LID,mirror,neighbor
from lip_rings import BOOTH
from raster import raster
from .project import normal_field,angular,visible
from .volume import dot
from .strain import limit


def fit_detail(mid,quads,exterior,protected,panels,span,*,smooth=.18):
    ids,faces=np.unique(quads[exterior],return_inverse=True)
    faces=faces.reshape(-1,4)
    v=mid[ids]
    t=triangles(faces)
    W=neighbor(len(ids),faces)
    n=normals(v,faces)
    x,y,z=v.T/span
    front=ramp(-.95,-.23,z)*ramp(1.05,.60,abs(x))*ramp(1.18,.71,y)
    axis=unit((1-front[:,None])*unit(W@(W@n))+front[:,None]*[0,0,1.])
    # Never displace the mouth lining, eyelid openings, or lower neck.
    fixed=protected[ids].copy()
    for _ in range(4):
        fixed=np.maximum(fixed,.68*(W@fixed))
    axis*=((1-fixed)*ramp(-1.73,-1.3,y)*ramp(1.65,1.2,y)*ramp(-2.2,-1.6,z))[:,None]
    i,j=sparse.triu(W,1).nonzero()
    e=v[j]-v[i]
    length=np.linalg.norm(e,axis=1)
    a,b,c=v[t].transpose(1,0,2)
    area=np.bincount(t.ravel(),np.repeat(np.linalg.norm(np.cross(b-a,c-a),axis=1)/6,3),minlength=len(v))
    density=np.minimum(2.,(area[i]+area[j])*.5/np.maximum(length**2,.12))
    L=sparse.eye(len(v))-W
    ix,ptr=np.c_[i,j].ravel(),np.arange(0,2*len(i)+1,2)
    def edge_matrix(entries):
        return sparse.csr_matrix((entries.ravel(),ix,ptr),shape=(len(i),len(v)))
    G=edge_matrix(np.tile([1.,-1.],(len(i),1)))
    prior=(G.T@sparse.diags(smooth*density)@G+.32*L.T@L+
           sparse.diags(.021*area+.018)).tocsr()
    A=prior.copy()
    rhs=np.zeros(len(v))
    used={}
    for name,o in panels.items():
        if o.normal is None:
            continue
        pos=o.cam.project(v)
        R=o.cam.R
        _,_,depth=raster(pos,t,o.w,o.h)
        view=o.cam.normals(v,n)
        good=visible(pos,depth,o,view)
        if good.sum()<100:
            continue
        field=normal_field(o,pos,view,good)
        angle=angular(field,view)
        # Moderate disagreement is expected across curved folds. A back-facing
        # predicted plane or an occluded endpoint has no geometric authority.
        quality=good*ramp(.28,.78,view[:,2])*ramp(.15,.55,field[:,2])*ramp(68,22,angle)
        quality*=1-(1-o.confidence)*ramp(-.64,-1.1,y)*ramp(-1.3,-.48,z)
        if name!='front':
            quality*=.62 if name in ('left','right') else .24
        weight=np.minimum(quality[i],quality[j])*density
        target_normals=unit(o.cam.pull(v,field@R))
        plane=unit(target_normals[i]+target_normals[j])
        target=-dot(plane,e)
        weight/=1+(target/np.maximum(.5*length,.18))**2
        B=edge_matrix(np.c_[-dot(plane,axis[i]),dot(plane,axis[j])])
        weighted=B.multiply(weight[:,None])
        A+=weighted.T@B
        rhs+=weighted.T@target
        used[name]=int(np.sum(weight>.01))
    result=spsolve(A.tocsc(),rhs)
    cap=.026*span
    displacement,guard=limit(v,t,axis*(cap*np.tanh(result/cap))[:,None],fixed>=1.)
    delta=np.zeros_like(mid)
    delta[ids]=displacement
    return delta,dict(edges=used,peakMm=float(abs(delta).max()),strain=guard,
                      rmsMm=float(np.sqrt(np.mean(dot(displacement,displacement)))))


def refined(body,weights,ids,q,tag,panels,span):
    S,f=catmull(len(ids),q)
    p=S@body[ids]
    lock=np.zeros(len(body))
    for side in BOOTH:
        lock[side[:2]]=1
    lock[np.r_[LID,mirror()[LID]]]=1
    delta,info=fit_detail(p,f,tag.repeat(4)==0,S@lock[ids],panels,span)
    U,ff=catmull(len(p),f)
    return U@p,ff,U@(S@weights[ids]),U@delta,info
