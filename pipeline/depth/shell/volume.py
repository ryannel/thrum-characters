"""Move a continuous surface by a shared volumetric deformation.

Each measurement addresses only the directions its camera observes.
The basis also moves hidden material in a fold. A correction cannot stamp
a second, disjoint copy of the measured structure.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from base import unit
from .surface import normals,average
from .deform import metrics
from .outline import constraints,votes
from .patches import find


def lattice(points,pitch):
    """C1 volumetric displacement and a dimensionless bending prior."""
    x=points/pitch
    cell=np.floor(x+.5).astype('i')
    lo=cell.min(0)-1
    dims=cell.max(0)-lo+2
    offsets=np.mgrid[-1:2,-1:2,-1:2].reshape(3,-1).T
    lookup=np.arange(3)[None,:]*3+offsets+1
    delta=np.abs(x[:,:,None]-cell[:,:,None]-np.arange(-1,2))
    basis=np.where(delta<.5,.75-delta**2,.5*(1.5-delta)**2).reshape(-1,9)
    weights=basis[:,lookup[:,0]]*basis[:,lookup[:,1]]*basis[:,lookup[:,2]]
    stride=np.array([dims[1]*dims[2],dims[2],1])
    packed=((cell-lo)@stride)[:,None]+(offsets@stride)[None,:]
    codes,idx=np.unique(packed,return_inverse=True)
    B=sparse.csr_matrix((weights.ravel(),idx.ravel(),np.arange(0,weights.size+1,27)),shape=(len(x),len(codes)))
    cells=np.asarray(np.unravel_index(codes,dims)).T
    i,j=cKDTree(cells).query_pairs(1.01,output_type='ndarray').T
    adj=sparse.csr_matrix((np.ones(len(i)),(i,j)),shape=(len(codes),)*2)
    adj=adj+adj.T
    lap=sparse.diags(np.asarray(adj.sum(1)).ravel())-adj
    prior=.04*sparse.eye(len(codes))+.36*lap+.23*(lap@lap)
    return B,prior


def direction(a):
    return a[:,:,None]*a[:,None,:]


def observations(v,t,images,span,*,spacing,pitch,rim,depth,step,**options):
    n=normals(v,t)
    g=average(t,len(v))
    guide=unit(g@(g@n))
    mass,_=metrics(v,t)
    rows=[]
    info={}
    for e in images:
        q,c,seen,d=find(v,t,n,e,span,pitch=pitch,step=step,**options)
        if len(q):
            x,y,u,w,b,score,z,energy,cyc=q.T
            p=c.unproject(np.c_[x,y,d[y.astype('i'),x.astype('i')]])
            delta=(np.c_[u,-w]@c.R[:2])/c.scale
            normal=c.R[2]
            length=np.linalg.norm(delta,axis=1)
            weight=b*e.gain*(step/spacing)**2
            axes=np.broadcast_to(np.eye(3)-np.outer(normal,normal),(len(p),3,3))
            rows.append((p,delta,axes,weight))
            info[e.name]=dict(count=len(q),shiftMm=np.percentile(length,[50,90]).tolist(),
                              peak=float(np.average(score,weights=b)),before=float(np.average(z,weights=b)))
        if rim or depth:
            ref=constraints(e,span*pitch)
            dz,zw,ds,sw=votes(v,t,guide,ref,e,span)
            edge=unit(guide-(guide@c.R[2])[:,None]*c.R[2])
            for axis,mag,conf in [(edge,ds,sw*rim*spacing/pitch),(guide,dz,zw*depth)]:
                use=np.flatnonzero(conf>.01)
                if len(use):
                    scale=.075*span
                    move=(scale*np.tanh(mag[use]/scale))[:,None]*axis[use]
                    weight=mass[use]*conf[use]*e.gain/(spacing*span)**2
                    rows.append((v[use],move,direction(axis[use]),weight))
    return rows,info


def solve(v,rows,pitch,free,*,reg,iterations=8,robust=.45):
    if not rows:
        return np.zeros_like(v)
    p,d,A,w=map(np.vstack,zip(*[(p,d,A,w[:,None]) for p,d,A,w in rows]))
    w=w[:,0]
    B,prior=lattice(np.vstack([v,p]),pitch)
    base=B[:len(v)]
    B=B[len(v):]
    # Penalise displacement near fixed geometry in the field itself.
    # A final multiplication enforces exact locks.
    pinned=np.flatnonzero(free<.99)
    if len(pinned):
        F=base[pinned]
        strength=(1.-free[pinned])**2
        norm=np.asarray(F.T@strength).ravel()
        importance=3.*strength/np.maximum(np.asarray(F@norm).ravel(),1.)
        prior=prior+F.T@sparse.diags(importance)@F
    offset=np.zeros((B.shape[1],3))
    for k in range(2 if robust else 1):
        alpha=w
        if k:
            err=np.einsum('ijk,ik->ij',A,B@offset)-d
            alpha=w/np.sqrt(1.+np.sum(err**2,axis=1)/(pitch*robust)**2)
        H=B.T@sparse.diags(alpha,format='csr')
        M=splu((H@B+reg*prior).tocsc())
        # Fixed point iteration for the positive semi-definite projection
        # tensors. The Hessian bounds are shared across XYZ.
        for _ in range(iterations):
            prev=B@offset
            goal=d+prev-np.einsum('ijk,ik->ij',A,prev)
            offset=M.solve(H@goal)
    return (base@offset)*free[:,None]


def register(v,t,images,span,free,*,spacing=.248,reg=.038,rim=.16,depth=0.,pitch=.017,
             step=.16,robust=.45,**options):
    rows,info=observations(v,t,images,span,spacing=spacing,rim=rim,depth=depth,
                           pitch=pitch,step=step,**options)
    return solve(v,rows,spacing*span,free,reg=reg,robust=robust),info
