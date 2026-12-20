"""Remove slow drift from a correction along the surface, in any units."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def separate(v,t,delta,sigma,detail,*,fixed=None):
    """High and low bands of a displacement on the connected surface.

    Implicit surface heat equation with time sigma²/2. Keep the diffusion
    distance in each step below the shortest measured radius. Inactive
    attachments provide zero boundary conditions.
    """
    if not np.isfinite((sigma,detail)).all() or not 0<detail<=sigma:
        raise ValueError('Expected positive ordered scales')
    v=np.asarray(v,float)
    delta=np.asarray(delta,float)
    if v.shape!=delta.shape or v.ndim!=2 or v.shape[1]!=3 or not np.isfinite([v,delta]).all():
        raise ValueError('Expected finite points and displacements')
    a,b,c=v[t].transpose(1,0,2)
    twice=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    if np.any(twice<=0):
        raise ValueError('Degenerate triangle in heat operator')
    mass=np.bincount(t.ravel(),weights=(twice/6.).repeat(3),minlength=len(v))
    free=mass>0
    if fixed is not None:
        if fixed.shape!=free.shape or fixed.dtype!=bool or np.any(delta[fixed]):
            raise ValueError('Fixed attachments must have zero displacement')
        free&=~fixed
    low=np.zeros_like(v)
    steps=int(np.ceil((sigma/detail)**2))
    if free.any():
        w=np.stack([np.einsum('ij,ij->i',u-p,q-p)/(2.*twice)
                    for p,u,q in ((a,b,c),(b,c,a),(c,a,b))],axis=1)
        edges=sparse.csr_matrix((w.ravel(),(t[:,[1,2,0]].ravel(),t[:,[2,0,1]].ravel())),
                                shape=(len(v),len(v)))
        edges=edges+edges.T
        L=sparse.diags(np.asarray(edges.sum(axis=1)).ravel())-edges
        K=sparse.diags(mass[free])+sigma**2/(2.*steps)*L[free][:,free]
        heat=splu(K.tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,
                  options={'SymmetricMode':True})
        u=delta[free]
        for _ in range(steps):
            u=heat.solve(mass[free,None]*u)
        low[free]=u
    high=np.zeros_like(v)
    high[free]=delta[free]-low[free]
    return high,low
