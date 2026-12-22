"""Preserve a change of normal across the shared edge of two visible faces.

For reconstructed and observed unit directions m and n, compare
(m_left - m_right) with (n_left - n_right). A real fold can have zero
loss. No relation is imposed across separate banks of an occlusion.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from . import projective


def adjacent(faces):
    """Pairs of faces on interior edges only, in deterministic vertex order."""
    if (faces.ndim!=2 or faces.shape[1]!=3 or not len(faces) or
            faces.dtype.kind not in "ui" or faces.min()<0 or faces.max()>=2**31):
        raise ValueError("Check triangle indices")
    edges = np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])).astype(np.int64)
    a,b = edges.T
    ident = np.minimum(a,b)*(int(faces.max())+1)+np.maximum(a,b)
    order = np.argsort(ident,kind="stable")
    same = np.flatnonzero(np.diff(ident[order])==0)
    if np.any(a==b) or np.any(np.diff(same)==1):
        raise ValueError("Degenerate or nonmanifold edge")
    left,right = order[same],order[same+1]
    if np.any(a[left]!=b[right]):
        raise ValueError("Inconsistent winding")
    return np.column_stack((left,right))%len(faces)


@dataclass
class Changes:
    planes: projective.Objective
    pairs: np.ndarray
    weight: np.ndarray

    @property
    def camera(self):
        return self.planes.camera

    @property
    def start(self):
        return self.planes.start

    def evaluate(self,w,full):
        obj = self.planes
        base = obj.evaluate(w,full)
        if not full and not np.isfinite(base):
            return np.inf
        normal,length = projective.normals(obj.matrix,w[obj.faces])
        mismatch = normal-obj.target
        a,b = self.pairs.T
        diff = mismatch[a]-mismatch[b]
        loss = .5*self.weight@projective.dot(diff,diff)
        if not full:
            return base+loss
        value,rhs,system = base

        # Differentiate the unit normal on the actual triangle in camera
        # space. Shared endpoints contribute through both Jacobians.
        component = np.einsum("ni,nij->nj",normal,obj.matrix)
        jac = (obj.matrix-normal[:,:,None]*component[:,None,:])/length[:,None,None]
        both = np.concatenate((jac[a],-jac[b]),axis=2)
        ids = np.concatenate((obj.faces[a],obj.faces[b]),axis=1)
        grad = np.einsum("nij,ni->nj",both,diff*self.weight[:,None])
        rhs += np.bincount(ids.ravel(),weights=grad.ravel(),minlength=len(w))
        gram = np.einsum("nij,nik->njk",both,both)*self.weight[:,None,None]
        i = np.broadcast_to(ids[:,:,None],gram.shape)
        j = np.broadcast_to(ids[:,None,:],gram.shape)
        extra = sparse.coo_matrix((gram.ravel(),(i.ravel(),j.ravel())),shape=system.shape)
        return value+loss,rhs,system+extra.tocsr()


def preserve(planes, gain, *, floor=None, degrees=5.):
    """Use a symmetric weight for each pair in a local projective solve."""
    if (not np.isfinite(gain) or gain<=0 or
            not np.isfinite(planes.area).all() or np.any(planes.area<=0)):
        raise ValueError("Check area and influence")
    pairs = adjacent(planes.faces)
    if not len(pairs):
        raise ValueError("No shared interior edges")
    a,b = pairs.T
    weight = np.sqrt(planes.area[a]*planes.area[b])
    if floor is not None:
        if not np.isfinite([floor,degrees]).all() or not (0.<floor<=gain and 0.<degrees<90.):
            raise ValueError("Check minimum weight and angular scale")
        # Give more influence to changes on nearly parallel observed planes.
        # The target is a difference of unit vectors, in chord units.
        chord = np.linalg.norm(planes.target[a]-planes.target[b],axis=1)
        gain = floor+(gain-floor)*np.clip(1.-chord/np.deg2rad(degrees),0.,1.)
    return Changes(planes,pairs,gain*weight)
