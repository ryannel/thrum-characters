"""Apply a direction limit only at vertices with an original observation."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from . import fan, projective


@dataclass
class Constraint:
    planes: projective.Objective
    incident: np.ndarray
    measured: np.ndarray
    weight: np.ndarray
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
        else:
            if not np.isfinite(base):
                return np.inf
            value = base
        # fan.angles evaluates the mean of three terms. Evaluate one term
        # at a time, keeping exactly 1/3 of the face area per measured corner.
        # Refinement vertices and missing rays contribute nothing.
        for start in range(0,len(self.incident),chunk):
            block = slice(start,start+chunk)
            rows = self.incident[block]
            ids = plane.faces[rows]
            single = self.measured[block,None,:]
            corners = np.broadcast_to(single,(len(rows),3,3))
            terms = fan.angles(plane.matrix[rows],w[ids],corners,self.knee,self.width,self.gain,full)
            area = plane.area[rows]*self.weight[block]/3.
            if full:
                loss,grad,gram = terms
                rhs += np.bincount(ids.ravel(),(grad*area[:,None]).ravel(),len(w))
                blocks = gram*area[:,None,None]
                i = np.broadcast_to(ids[:,:,None],blocks.shape)
                j = np.broadcast_to(ids[:,None,:],blocks.shape)
                addition = sparse.coo_matrix((blocks.ravel(),(i.ravel(),j.ravel())),shape=system.shape)
                system = system + addition.tocsr()
            else:
                loss = terms
            value += float(area@loss)
        return (value,rhs,system) if full else value


def constrain(planes, directions, valid, *, degrees=4.5, width=.09, gain=1.2, weight=None):
    """Use one cone per measured ray. Missing entries may contain NaN."""
    n = len(planes.start)
    if (directions.shape!=(n,3) or valid.shape!=(n,) or valid.dtype!=bool or
            not np.isfinite([degrees,width,gain]).all() or not 0<degrees<90 or
            width<=0 or gain<0):
        raise ValueError("Check sampled directions and angular limit")
    if weight is None:
        weight = np.ones(len(planes.faces))
    if (weight.shape!=(len(planes.faces),) or not np.isfinite(weight).all() or
            (weight<0.).any() or (weight>1.).any()):
        raise ValueError("Check per-face confidence in the broad observation")
    face,corner = np.nonzero(valid[planes.faces])
    measured = directions[planes.faces[face,corner]].astype(float)
    length = np.linalg.norm(measured,axis=1)
    if not np.isfinite(length).all() or np.any(length<1.e-6):
        raise ValueError("Invalid measured normal")
    knee = 2.*np.sin(np.deg2rad(degrees)*.5)**2
    return Constraint(planes,face,measured/length[:,None],weight[face],knee,knee*width,gain)
