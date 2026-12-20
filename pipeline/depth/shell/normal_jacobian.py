"""Derivative of the normal that a smooth shaded mesh actually presents.

A desired normal at the centre of a triangle and the normalized sum of
incident face areas at a vertex are different measurements. Optimizing
the first only can erase thin relief. Here h[j] moves vertex j on its
own axis and the sparse matrices differentiate all three components
of every exported vertex normal with respect to those heights.
"""
import numpy as np
from scipy import sparse
from .normal_fit import scalar


def derivative(v,t,axis):
    n=len(v)
    # A vertex receives each of its incident area vectors once. Using
    # incidence also handles a noncyclic fan at an open attachment.
    verts=t.ravel()
    incidence=sparse.csr_matrix((np.ones(t.size,'f'),verts,
        np.arange(0,t.size+1,3,dtype=np.int32)),shape=(len(t),n))
    gather=incidence.T.tocsr()
    corner=np.empty((len(t),3,3),v.dtype)
    area=np.empty((len(t),3),v.dtype)
    for start in range(0,len(t),64000):
        sl=slice(start,start+64000)
        i,j,k=t[sl].T
        a,b,c=v[i],v[j],v[k]
        area[sl]=np.cross(b-a,c-a)
        corner[sl,0]=np.cross(axis[i],b-c)
        corner[sl,1]=np.cross(axis[j],c-a)
        corner[sl,2]=np.cross(axis[k],a-b)
    total=gather@area
    size=np.maximum(np.linalg.norm(total,axis=1),1.e-12)
    unit=total/size[:,None]
    mass=gather@np.linalg.norm(area,axis=1)/6.
    mats=[]
    for component in range(3):
        data=corner[:,:,component].ravel()
        change=sparse.csr_matrix((data,verts,incidence.indptr),shape=incidence.shape)
        mats.append(gather@change)
    del corner,gather,area
    radial=sum(m.multiply(unit[:,j,None]) for j,m in enumerate(mats)).tocsr()
    for j,m in enumerate(mats):
        tangent=m-radial.multiply(unit[:,j,None])
        mats[j]=tangent.multiply(1./size[:,None]).tocsr()
    return unit,mass,mats


def assemble(v,t,axis,now,target,confidence):
    """Gauss–Newton contribution to the displacement system."""
    _,area,mats=derivative(v,t,axis)
    # An antiparallel normal cannot be made front-facing by a small
    # first order step. Keep that residual in the independent report.
    weight=np.float32(area*confidence*np.clip(1.+scalar(now,target),0.,1.))
    rhs=np.zeros(len(v),'f')
    stiffness=None
    for j,matrix in enumerate(mats):
        adjoint=matrix.T.tocsr()
        rhs+=adjoint@(weight*(target[:,j]-now[:,j]))
        term=adjoint@matrix.multiply(weight[:,None]).tocsr()
        stiffness=term if stiffness is None else stiffness+term
    return stiffness,rhs
