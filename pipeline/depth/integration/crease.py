"""A narrow inferred connection between two separately observed faces of a fold.

All original vertices survive. Subdivide only edges crossed by a signed
curve. Each edge has one pair of new vertices. The strip joining the two
sides remains in the topology but has no observations of its own.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from . import projective


@dataclass
class Strip:
    xy: np.ndarray
    faces: np.ndarray
    connector: np.ndarray
    parents: np.ndarray

    def order(self, height):
        measured = len(self.xy)-len(self.parents)
        gap = height[measured::2]-height[measured+1::2]
        if len(height)!=len(self.xy) or not np.isfinite(gap).all() or not (gap>0.).all():
            raise ValueError("Reversed depth across the fold")
        return gap


def subdivide(xy, faces, signed, *, width=.22, half_distance=None):
    """Split one crossing from contour to contour, preserving the projected area.

    The negative side must be nearer. A small margin avoids creating slivers
    at observations that land on the curve. A crossing must reach both
    boundaries of the supplied chart. The caller must also check that these
    two boundary edges are real open edges of the original mesh.
    """
    if (xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all()
            or signed.shape!=(len(xy),) or not np.isfinite(signed).all()
            or faces.ndim!=2 or faces.shape[1]!=3 or not len(faces)
            or faces.dtype.kind not in "iu" or faces.min()<0 or faces.max()>=len(xy)
            or not .05<=width<=.5):
        raise ValueError("Check screen vertices, signed crossing and strip width")
    if half_distance is not None and not 0<half_distance<1:
        raise ValueError("Check screen distance to the join")
    positive = signed>=0
    sides = positive[faces]
    mixed = sides.any(axis=1)&~sides.all(axis=1)
    points,normal,connector = [],[],[]
    edges,used,adjacent = {},Counter(),{}
    for face in faces[mixed]:
        regions = [[],[],[]]
        crossing = []
        for a,b in zip(face,np.roll(face,-1),strict=True):
            regions[2*int(positive[a])].append(a)
            if positive[a]==positive[b]:
                continue
            i,j = (int(b),int(a)) if positive[a] else (int(a),int(b))
            if (i,j) not in edges:
                start = len(xy)+len(points)
                edges[i,j] = start,start+1
                if half_distance is None:
                    left = np.clip(-signed[i]/(signed[j]-signed[i]),.15,.85)*(1-width)
                    right = left+width
                else:
                    # Use two level sets of the same signed distance. Keep
                    # the junction inside the edge when a vertex is on it.
                    a0 = max(-signed[i],1.6*half_distance)
                    a1 = max(signed[j],1.6*half_distance)
                    left = (a0-half_distance)/(a0+a1)
                    right = (a0+half_distance)/(a0+a1)
                delta = xy[j]-xy[i]
                points.extend([xy[i]+delta*left,xy[i]+delta*right])
            lo,hi = edges[i,j]
            crossing.append(lo)
            used[lo] += 1
            regions[0].append(lo)
            regions[1].extend([hi,lo] if positive[a] else [lo,hi])
            regions[2].append(hi)
        i,j = crossing
        adjacent.setdefault(i,set()).add(j)
        adjacent.setdefault(j,set()).add(i)
        for part,polygon in enumerate(regions):
            target = connector if part==1 else normal
            target.extend((polygon[0],polygon[k],polygon[k+1]) for k in range(1,len(polygon)-1))
    ends = [i for i,n in used.items() if n==1]
    if len(ends)!=2 or max(used.values())>2:
        raise ValueError("Expected one crossing with two ends")
    connected = set()
    todo = [ends[0]]
    while todo:
        i = todo.pop()
        connected.add(i)
        todo.extend(adjacent[i]-connected)
    if len(connected)!=len(used):
        raise ValueError("Disconnected crossings")
    pts = np.vstack((xy,points))
    tri = np.vstack((faces[~mixed],normal,connector)).astype(faces.dtype)
    mid = np.arange(len(tri))>=len(tri)-len(connector)
    return Strip(pts,tri,mid,np.array(list(edges),dtype=int).ravel())


def require_open_ends(strip, original_indices, faces):
    """Do not introduce a T junction if a local solve stopped in a cell."""
    parents = original_indices[strip.parents.reshape(-1,2)]
    count = np.bincount(strip.faces[strip.connector].ravel(),minlength=len(strip.xy))
    multiplicity = count[len(original_indices):].reshape(-1,2).sum(axis=1)
    ends = parents[multiplicity==3]
    if len(ends)!=2 or not np.isin(multiplicity,[3,6]).all():
        raise ValueError("Invalid connector topology")
    for a,b in ends:
        if np.count_nonzero((faces==a).any(axis=1)&(faces==b).any(axis=1))!=1:
            raise ValueError("Crossing stopped inside a triangle patch")


def tangent_seed(job, points, *, minimum=.15):
    """Solve the first-order plane equations before optimising finite angles.

    In pixel units w=s z/(1-k z), the target is (-w_x,w_y)=
    (nx,ny)(1+k w/s)/(nz-k(x nx-y ny)/s). Freeze the slowly varying
    numerator in the first solve. Zero-area terms never couple the sides.
    """
    v = job.start
    xy = points[job.faces].mean(axis=1)-job.camera.center
    axis = job.target
    k = job.camera.inverse_distance/job.camera.scale
    incidence = axis[:,2]-k*(axis[:,0]*xy[:,0]-axis[:,1]*xy[:,1])
    factor = 1.+k*v[job.faces].mean(axis=1)
    slope = axis[:,:2]*(factor/np.maximum(minimum,incidence))[:,None]
    weight = job.area*np.clip(incidence,minimum,1.)**2
    op = job.matrix[:,:2,:]
    j = np.broadcast_to(job.faces[:,None,:],op.shape).ravel()
    i = np.repeat(np.arange(2*len(op)),3)
    a = sparse.coo_matrix((op.ravel(),(i,j)),shape=(2*len(op),len(v))).tocsr()
    left = a.T@sparse.diags(np.repeat(weight,2))
    seed = spsolve(left@a+sparse.diags(job.screen),left@slope.ravel()+v*job.screen,
                   permc_spec="MMD_AT_PLUS_A")
    if not np.isfinite(seed).all():
        raise ValueError("Unbounded slope fit")
    return seed


@dataclass
class Limited(projective.Objective):
    """Add a soft axial limit on the original supported observations only."""
    observed: np.ndarray | None = None
    original: np.ndarray | None = None
    limit: float = .010
    gain_limit: float = .5

    def __post_init__(self):
        if (self.observed is None or self.observed.shape!=self.start.shape
                or self.observed.dtype!=bool or not np.isfinite([self.limit,self.gain_limit]).all()
                or min(self.limit,self.gain_limit)<=0):
            raise ValueError("Check original support and range limit")
        if self.original is None:
            self.original = self.single
        if self.original.shape!=self.start.shape or not np.isfinite(self.original).all():
            raise ValueError("Missing range for the original support")

    def evaluate(self,w,full,chunk=131072):
        state = super().evaluate(w,full,chunk)
        if not full and not np.isfinite(state):
            return state
        scale = self.camera.scale
        den = 1.+self.camera.inverse_distance*w/scale
        residual = w/den-self.original
        excess = np.maximum(0.,np.abs(residual)-self.limit*scale)*self.observed
        d = self.gain_limit
        extra = .25*d*np.sum(excess**4)
        if not full:
            return state+extra
        value,gradient,matrix = state
        matrix.setdiag(matrix.diagonal()+3*d*excess**2/den**4)
        return value+extra,gradient+d*np.sign(residual)*excess**3/den**2,matrix
