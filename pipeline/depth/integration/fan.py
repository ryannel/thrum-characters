"""Constrain each plane against the measurements at all three of its corners."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import expit

from . import projective


def angles(matrix, w, corners, knee, width, gain, full):
    """Add a soft angular limit to the ordinary plane fit.

    One ray may hit any of several triangles after projection and float32
    export. Each incident triangle sees the direction at that vertex. Use
    a smooth hinge in 1 - cosine. The transition width has the same units.
    The second derivative uses a positive Gauss-Newton approximation.
    """
    n,length = projective.normals(matrix,w)
    align = np.einsum("ni,nri->nr",n,corners)
    ratio = (1.-align-knee)/width
    value = gain*width*(np.logaddexp(ratio,0.)-np.logaddexp(-knee/width,0.)).mean(axis=1)
    if not full:
        return value
    p = expit(ratio)
    slope = (gain/3.)*p
    change = slope*(1.-p)/width
    jac = np.einsum("ijk,irj->irk",matrix,align[:,:,None]*n[:,None,:]-corners)
    jac /= length[:,None,None]
    grad = np.einsum("ir,irk->ik",slope,jac)
    v = np.einsum("ijk,ij->ik",matrix,n)
    gram = np.einsum("ijk,ijl->ikl",matrix,matrix)
    gram -= v[:,:,None]*v[:,None,:]
    gram *= (slope.sum(axis=1)/length**2)[:,None,None]
    gram += np.einsum("irk,irl->ikl",change[:,:,None]*jac,jac)
    return value,grad,gram


@dataclass
class Constraint:
    planes: projective.Objective
    corners: np.ndarray
    knee: float
    width: float
    gain: float

    @property
    def camera(self):
        return self.planes.camera

    @property
    def start(self):
        return self.planes.start

    def evaluate(self, w, full, chunk=131072):
        plane = self.planes
        base = plane.evaluate(w,full,chunk)
        if full:
            value,rhs,system = base
            blocks = np.empty((len(plane.faces),3,3))
        else:
            if not np.isfinite(base):
                return np.inf
            value = base
        for start in range(0,len(plane.faces),chunk):
            block = slice(start,start+chunk)
            ids = plane.faces[block]
            output = angles(plane.matrix[block],w[ids],self.corners[ids],
                            self.knee,self.width,self.gain,full)
            area = plane.area[block]
            if full:
                loss,grad,gram = output
                rhs += np.bincount(ids.ravel(),(grad*area[:,None]).ravel(),len(w))
                blocks[block] = gram*area[:,None,None]
            else:
                loss = output
            value += float(area@loss)
        if not full:
            return value
        i = np.broadcast_to(plane.faces[:,:,None],blocks.shape)
        j = np.broadcast_to(plane.faces[:,None,:],blocks.shape)
        additional = sparse.coo_matrix((blocks.ravel(),(i.ravel(),j.ravel())),shape=system.shape)
        return value,rhs,system+additional.tocsr()


def constrain(planes, directions, *, degrees=4.5, width=.09, gain=65.):
    """Width is relative to the half-squared chord at the requested angle."""
    if (directions.shape!=(len(planes.start),3) or not np.isfinite(directions).all() or
            not np.isfinite([degrees,width,gain]).all() or not 0<degrees<90 or
            width<=0 or gain<0):
        raise ValueError("Check corner directions and angular limit")
    n = directions.astype(float)
    length = np.linalg.norm(n,axis=1)
    if (length<1.e-6).any():
        raise ValueError("Missing surface observation")
    limit = 2.*np.sin(np.deg2rad(degrees)*.5)**2
    return Constraint(planes,n/length[:,None],limit,width*limit,gain)


def bounds(faces, observed, actual):
    """Worst and best cosine at a vertex. Empty fans have an inverted interval."""
    if (faces.shape!=actual.shape or faces.ndim!=2 or faces.shape[1]!=3 or
            faces.dtype.kind not in "iu" or not len(faces) or faces.min()<0 or
            faces.max()>=len(observed) or observed.shape!=(len(observed),3) or
            not np.isfinite(observed).all() or not np.isfinite(actual).all()):
        raise ValueError("Check triangle and direction arrays")
    lo = np.full(len(observed),np.inf)
    hi = np.full(len(observed),-np.inf)
    for k in range(3):
        ids = faces[:,k]
        values = np.einsum("ij,ij->i",observed[ids],actual)
        np.minimum.at(lo,ids,values)
        np.maximum.at(hi,ids,values)
    return lo,hi
