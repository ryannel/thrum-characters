"""A local plane fit on either side of a projected overlap."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from . import projective


def bending(xy, pairs, tip):
    """Integrate squared second differences along each open bank.

    Subdivision puts vertices at unequal distances. Penalising second
    differences by row index would turn a straight line into a sawtooth.
    Measure distance along the projected curve. The two sides have only
    the tip in common. There is no penalty on the gap between them.
    """
    if (xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all() or
            pairs.ndim!=2 or pairs.shape[1]!=2 or len(pairs)<2 or
            pairs.dtype.kind not in "iu" or pairs.min()<0 or pairs.max()>=len(xy)
            or not 0<=tip<len(xy) or np.any(pairs==tip)
            or len(np.unique(pairs))!=pairs.size
            or not np.array_equal(xy[pairs[:,0]],xy[pairs[:,1]])):
        raise ValueError("Check paired edge intersections")
    p = xy[pairs[:,0]]
    order = np.argsort(p[:,1],kind="stable")
    if np.any(np.diff(np.r_[xy[tip,1],p[order,1]])<=0.):
        raise ValueError("Expected a single row-monotone trace")
    def side(index):
        ids = np.r_[tip,pairs[order,index]]
        pitch = np.linalg.norm(np.diff(xy[ids],axis=0),axis=1)
        length = (pitch[1:]+pitch[:-1])/2.
        idx = np.stack([ids[:-2],ids[1:-1],ids[2:]],axis=1)
        a,b = 1./pitch[:-1],1./pitch[1:]
        val = np.stack([a,-a-b,b],axis=1)/np.sqrt(length)[:,None]
        return sparse.csr_matrix((val.ravel(),idx.ravel(),np.arange(0,val.size+3,3)),
                                 shape=(len(idx),len(xy)))
    return sparse.vstack([side(0),side(1)]).tocsr()


@dataclass
class Local:
    """Use the ordinary plane solver on the small free block of a clipped chart.

    Very short edges can make the iterative solver miss its residual target.
    Remove the fixed rows exactly. Use the same line search and direct solve
    as the original projected plane fit.
    """
    body: object
    free: np.ndarray
    operator: object
    weight: float

    @property
    def camera(self):
        return self.body.camera

    @property
    def start(self):
        return self.body.start[self.free]

    def evaluate(self, local, full):
        w = self.body.start.copy()
        w[self.free] = local
        state = self.body.evaluate(w,full)
        if self.operator is not None:
            op = self.operator
            residual = op@w
            loss = .5*self.weight*(residual@residual)
        else:
            loss = 0.
        if not full:
            return state+loss
        value,rhs,matrix = state
        if self.operator is not None:
            rhs += self.weight*(op.T@residual)
            matrix = matrix+self.weight*(op.T@op)
        return value+loss,rhs[self.free],matrix[self.free][:,self.free]

    def solve(self, passes):
        if (self.free.shape!=self.body.start.shape or self.free.dtype!=bool or
                not 0<self.free.sum()<=16000 or not isinstance(passes,int) or passes<1 or
                not np.isfinite(self.weight) or self.weight<0 or
                (self.operator is not None and self.operator.shape[1]!=len(self.free))):
            raise ValueError("Check local chart, free block and boundary term")
        adjusted,costs = projective.Objective.solve(self,passes)
        s,k = self.camera.scale,self.camera.inverse_distance
        z = self.body.start/(s+k*self.body.start)
        z[self.free] = adjusted
        return z,costs
