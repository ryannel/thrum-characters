"""Directional change of surface displacement near an observed silhouette."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates


@dataclass
class Strain:
    jacobian: sparse.csr_matrix
    weight: np.ndarray
    derivative: sparse.csr_matrix
    outward: np.ndarray

    def residual(self,move):
        return -np.einsum('ij,ij->i',self.derivative@move,self.outward)

    def constraint(self,move):
        return self.jacobian,self.residual(move),self.weight


def prepare(v,t,maps,camera,sdf,gradient,band,length,vote=1.):
    """Measure g.d(displacement)/d(ray) on each triangle in the initial patch.

    g is the world-space unit gradient of projected silhouette distance.
    Taking the dot product of each barycentric gradient with the ray
    implicitly projects that ray onto the surface tangent plane.
    """
    if not (band>0 and length>0 and vote>=0):
        raise ValueError('Expected positive lengths and a nonnegative camera weight')
    if gradient.shape!=(*sdf.shape,2) or sdf.ndim!=2:
        raise ValueError('Need a distance field and two image gradient components')
    a,b,c=v[t].transpose(1,0,2)
    face=np.cross(b-a,c-a)
    double=np.linalg.norm(face,axis=1)
    x,y,_=camera.project((a+b+c)/3.).T
    h,w=sdf.shape
    index=np.flatnonzero((double>0)&(x>=0)&(x<=w-1)&(y>=0)&(y<=h-1))
    pos=np.array([y[index],x[index]])
    def sample(field):
        return map_coordinates(field,pos,order=1,output=float)
    d=sample(sdf)/camera.scale
    g=np.column_stack([sample(gradient[...,0]),-sample(gradient[...,1])])
    g/=np.maximum(np.linalg.norm(g,axis=1,keepdims=True),np.finfo(float).eps)
    g=g@camera.R[:2]
    n=face[index]/double[index,None]
    taper=np.exp(-.5*(d/band)**2)*np.einsum('ij,ij->i',g,n)**2
    # Terms smaller than machine epsilon relative to their own peak cannot
    # affect the area integral at the same scale.
    use=taper>np.finfo(float).eps
    i=index[use]
    g=g[use]
    weight=vote*length**2*.5*double[i]*taper[use]
    ray=camera.R[2]
    edges=np.stack((c[i]-b[i],a[i]-c[i],b[i]-a[i]),axis=1)
    tangent=np.cross(ray,n[use])/double[i,None]
    values=np.einsum('ijk,ik->ij',edges,tangent)
    D=sparse.csr_matrix((values.ravel(),(np.arange(len(i)).repeat(3),t[i].ravel())),
                        shape=(len(i),len(v)))
    J=sum((D@m).multiply(axis[:,None]) for m,axis in zip(maps,g.T))
    return Strain(J.tocsr(),weight,D,g)
