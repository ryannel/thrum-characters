"""Directional change along a projected surface trace.

A line on one side of an overlap may hit non-neighbouring triangles. Both
positions keep their own field samples, including when a triangle occurs
in more than one pair. Reuse the shared two-plane Jacobian.
"""
from dataclasses import dataclass

import numpy as np

from . import dihedral


def chords(indices, normals, step):
    """Make pairs within each row. Reject missing endpoints and gaps along it."""
    if (indices.ndim!=2 or indices.dtype.kind!="i" or type(step) is not int or
            not 0<step<indices.shape[1] or normals.shape!=indices.shape+(3,)):
        raise ValueError("Check projected rows, directions and stride")
    seen = (indices>=0)&(np.linalg.norm(normals,axis=2)>.8)&np.isfinite(normals).all(axis=2)
    valid = np.lib.stride_tricks.sliding_window_view(seen,step+1,axis=1).all(axis=2)
    a,b = indices[:,:-step],indices[:,step:]
    keep = valid&(a!=b)
    pairs = np.stack((a[keep],b[keep]),axis=1)
    targets = np.stack((normals[:,:-step][keep],normals[:,step:][keep]),axis=1)
    return pairs,targets


@dataclass
class Samples:
    prior: object
    faces: np.ndarray
    matrix: np.ndarray
    target: np.ndarray

    @property
    def camera(self):
        return self.prior.camera

    @property
    def start(self):
        return self.prior.start

    def evaluate(self,w,full):
        return self.prior.evaluate(w,full)


def constrain(prior, pairs, targets, weight):
    """Keep the original objective once. Add a separate loss per sampled chord."""
    planes = prior.planes
    n = len(pairs)
    if (pairs.shape!=(n,2) or pairs.dtype.kind not in "iu" or not n or
            pairs.min()<0 or pairs.max()>=len(planes.faces) or np.any(pairs[:,0]==pairs[:,1]) or
            targets.shape!=(n,2,3) or not np.isfinite(targets).all() or
            not np.allclose(np.linalg.norm(targets,axis=2),1.,atol=1.e-5) or
            weight.shape!=(n,) or not np.isfinite(weight).all() or np.any(weight<0.)):
        raise ValueError("Check pair indices, unit directions and influence")
    active = weight>0.
    if not active.any():
        return prior
    index = pairs[active].ravel()
    samples = Samples(prior,planes.faces[index],planes.matrix[index],targets[active].reshape(-1,3))
    return dihedral.Changes(samples,np.arange(len(index)).reshape(-1,2),weight[active])
