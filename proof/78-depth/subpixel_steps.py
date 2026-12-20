"""Lateral equations on the actual projection of an occluding edge."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
import crossings
from depth.occlusion import transitions


@dataclass(frozen=True)
class Boundary:
    selected: np.ndarray
    alpha: np.ndarray
    edge: np.ndarray
    bary: np.ndarray
    gradient: np.ndarray
    cosine: np.ndarray


def locate(projected,faces,adjacent,p,q,start,end):
    """Intersect the projection with the exit of the last traversed triangle.

    A turn stops on the first backward-facing triangle. Its furthest
    point on the directed scan line is the shared fold. At an open edge
    the walk stops in the last forward triangle. Its upper limit gives
    the same construction. Require an unambiguous in-pixel intersection.
    """
    category,_,last=crossings.trace(projected,faces,adjacent,p,q,start,end)
    use=np.flatnonzero((category=='turn')|(category=='open'))
    last=last[use]
    scale=np.linalg.norm(q-p,axis=1)
    if np.any(scale==0.):
        raise ValueError('Endpoints must be distinct')
    direction=(q-p)[use]/scale[use,None]
    tri=faces[last]
    xyz=np.asarray(projected,np.float32)[:,:2].astype(float)
    a=xyz[tri]
    e=np.roll(a,-1,axis=1)-a
    signed=crossings.cross(e,direction[:,None])
    c=crossings.cross(e,p[use,None]-a)
    area=crossings.cross(e[:,0],e[:,1])
    limit=np.divide(-c,signed,out=np.full_like(c,np.inf),where=(signed*area[:,None]<0))
    j=limit.argmin(1)
    idx=np.arange(len(j))
    reach=limit[idx,j]
    edge=np.column_stack([tri[idx,j],tri[idx,(j+1)%3]])
    alpha=reach/scale[use]
    side=(alpha>0.)&(alpha<1.)&((limit==reach[:,None]).sum(1)==1)
    use,edge=use[side],edge[side]
    reach,direction,alpha=reach[side],direction[side],alpha[side]
    point=p[use]+reach[:,None]*direction
    u,v=xyz[edge].transpose((1,0,2))
    e=v-u
    length=np.linalg.norm(e,axis=1)
    beta=np.sum(e*(point-u),axis=1)/length**2
    g=np.column_stack((e[:,1],-e[:,0]))/length[:,None]
    cosine=np.sum(g*direction,axis=1)
    g*=np.sign(cosine)[:,None]
    valid=(beta>0.)&(beta<1.)&(cosine!=0.)
    return Boundary(use[valid],alpha[valid],edge[valid],np.c_[1.-beta,beta][valid],g[valid],abs(cosine[valid])),category


def move(alpha,delta):
    """Signed distance to the last sample whose first hit should change.

    A positive step expands the near sheet. A negative step retracts
    it. Inside one detector cell an arbitrary part of the nominal step
    may already be covered, so the discontinuity cost can tend to zero.
    """
    return delta+(delta<0)-alpha


def rows(v,t,view,maps,width,mass,buffer=None,occluder=None,*,log=None,adjacency=None):
    """Pressure on the two vertices of a measured fold, in world units.

    The caller owns the camera, initial depth gauge and robust scale. The
    original pixel loss selects the direction and the changed samples.
    """
    projected=view.camera.project(v)
    h,_,z=view.render(v,t) if buffer is None else buffer
    if occluder is not None:
        other,_,depth=view.render(*occluder)
        h=np.where((other>=0)&(depth>z),-1,h)
    cam=view.camera
    for y,x,axis,sign,delta,quality in transitions(view,h,z,width):
        if adjacency is None:
            adjacency=crossings.neighbors(t)
        p=np.column_stack([x,y])
        q=p+np.eye(2,dtype=int)[axis]*sign[:,None]
        rim,cls=locate(projected,t,adjacency,p,q,h[y,x],h[q[:,1],q[:,0]])
        use=rim.selected
        if not len(use):
            continue
        gradient=(rim.gradient*[1.,-1.])@cam.R[:2]
        distance=move(rim.alpha,delta[use])
        W=quality[use]*rim.cosine*mass*view.weight/cam.scale
        if view.confidence is not None:
            W*=view.confidence[y[use],x[use]]
        B=sparse.csr_matrix((rim.bary.ravel(),(np.arange(len(use)).repeat(2),rim.edge.ravel())),
                            shape=(len(use),len(v)))
        row=sum((B@m).multiply(w[:,None]) for m,w in zip(maps,gradient.T))
        target=rim.cosine*distance/cam.scale
        if log is not None:
            log.append(dict(view=view.name,axis=axis,count=len(use),excluded=len(cls)-len(use),
                continuous=int((cls=='continuous').sum()),positive=int((W>0).sum()),
                oldPixelMotion=float(np.sum(abs(delta[use]))),pixelMotion=float(np.sum(abs(distance))),
                witnesses=[dict(p=p[i],q=q[i],shift=delta[i],alpha=rim.alpha[j],cos=rim.cosine[j],
                   edge=rim.edge[j],bary=rim.bary[j],weight=W[j],target=target[j],
                   actual=[z[y[i],x[i]],z[q[i,1],q[i,0]]],measured=[view.z[y[i],x[i]],view.z[q[i,1],q[i,0]]])
                   for j,i in enumerate(use) if len(use)<=8]))
        yield row,target,W
