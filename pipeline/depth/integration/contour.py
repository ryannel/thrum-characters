"""Preserve an open rim on its camera rays while limiting sharp 3D turns."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .projective import dot
from .ray_height import _distance


def triples(faces, outer, active):
    """Trace consecutive exterior half-edges. Never join two different banks."""
    if (outer.ndim!=1 or outer.dtype!=bool or active.shape!=outer.shape or active.dtype!=bool or
            faces.ndim!=2 or faces.shape[1]!=3 or not len(faces) or faces.dtype.kind not in "iu" or
            faces.min()<0 or faces.max()>=len(outer)):
        raise ValueError("Check triangle indices and contour masks")
    edge = faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    edge = edge[outer[edge].all(axis=1)]
    if not len(edge) or (edge[:,0]==edge[:,1]).any() or len(np.unique(edge,axis=0))!=len(edge):
        raise ValueError("Missing or repeated directed contour edge")
    # Two opposite occurrences form a diagonal through the surface.
    _,index,count = np.unique(np.sort(edge,axis=1),axis=0,return_index=True,return_counts=True)
    j,k = edge[index[count==1]].T
    if len(np.unique(j))!=len(j) or len(np.unique(k))!=len(k):
        raise ValueError("Branch in exterior contour")
    links = np.full((2,len(outer)),-1,int)
    links[0,k],links[1,j] = j,k
    centre = np.flatnonzero(active&(links>=0).all(axis=0))
    if not len(centre):
        raise ValueError("No complete contour segment")
    return np.column_stack((links[0,centre],centre,links[1,centre]))


def directions(points):
    delta = np.diff(points,axis=1)
    length = np.linalg.norm(delta,axis=2)
    if not np.isfinite(length).all() or np.any(length<=1.e-12):
        raise ValueError("Coincident or invalid edge points")
    return delta/length[...,None],length


@dataclass
class Curve:
    """A dead zone in chord units leaves small turns free.

    Use an exact first derivative in inverse depth and a positive curvature
    approximation. Retain the derivative of the radial weight outside the
    dead zone. All incident triangle constraints come from the base objective.
    """
    body: object
    xy: np.ndarray
    chain: np.ndarray
    weight: np.ndarray
    tolerance: float

    @property
    def camera(self):
        return self.body.camera

    @property
    def start(self):
        return self.body.start

    def evaluate(self,w,full):
        base = self.body.evaluate(w,full)
        if not full and not np.isfinite(base):
            return np.inf
        c,chain = self.camera,self.chain
        k = c.inverse_distance
        den = c.scale+k*w
        if not np.isfinite(den).all() or (den<=0.).any():
            if not full:
                return np.inf
            raise ValueError("Contour crosses the camera")
        pos = c.unproject(np.column_stack((self.xy,w/den)))
        u,length = directions(pos[chain])
        delta = u[:,1]-u[:,0]
        size = np.linalg.norm(delta,axis=1)
        excess = np.maximum(0.,size-self.tolerance)
        value = .5*self.weight@(excess**2)
        if not full:
            return base+value
        cost,rhs,H = base
        centre = (self.xy-c.center)*k/c.scale
        ray = np.column_stack((centre*[-1.,1.],np.ones(len(w))))@c.R
        motion = (ray*(c.scale/den**2)[:,None])[chain]

        def derivative(i,r):
            return (r-u[:,i]*dot(u[:,i],r)[:,None])/length[:,i,None]

        a,b,d = np.moveaxis(motion,1,0)
        jac = np.stack((derivative(0,a),-derivative(0,b)-derivative(1,b),derivative(1,d)),axis=2)
        grad = np.einsum("ijk,ij->ik",jac,delta)
        denom = np.maximum(size,1.e-12)
        scale = self.weight*excess/denom
        rhs += np.bincount(chain.ravel(),(scale[:,None]*grad).ravel(),len(w))
        gram = np.einsum("ijk,ijl->ikl",jac,jac)*scale[:,None,None]
        radial = np.where(excess>0.,(self.weight-scale)/denom**2,0.)
        gram += radial[:,None,None]*grad[:,:,None]*grad[:,None,:]
        i,j = np.broadcast_arrays(chain[:,:,None],chain[:,None,:])
        extra = sparse.coo_matrix((gram.ravel(),(i.ravel(),j.ravel())),shape=H.shape)
        return cost+value,rhs,H+extra.tocsr()


def constrain(body,xy,chain,*,gain,tolerance):
    """Release projected corners. Their actual turn is visible in the silhouette."""
    _distance(body.camera)
    if (xy.shape!=(len(body.start),2) or not np.isfinite(xy).all() or
            chain.ndim!=2 or chain.shape[1]!=3 or not len(chain) or
            chain.dtype.kind not in "iu" or chain.min()<0 or chain.max()>=len(xy) or
            np.any(chain[:,0]==chain[:,2]) or
            not np.isfinite([gain,tolerance]).all() or gain<0 or not 0<=tolerance<2.):
        raise ValueError("Check contour indices, gain and chord tolerance")
    u,_ = directions(xy[chain])
    confidence = dot(u[:,0],u[:,1]).clip(0.,1.)
    return Curve(body,xy,chain,gain*confidence**2,tolerance)
