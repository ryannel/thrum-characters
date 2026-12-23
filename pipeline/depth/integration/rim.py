"""Limit excessive depth excursions on a connected outer boundary."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse


def stride(chain,count,steps):
    """Walk both ways along directed triples. Stop at a missing centre."""
    if (chain.ndim!=2 or chain.shape[1]!=3 or not len(chain) or
            chain.dtype.kind not in "iu" or chain.min()<0 or chain.max()>=count or
            not isinstance(steps,int) or steps<1 or 2*steps>=count or
            (np.diff(np.sort(chain,axis=1),axis=1)==0).any() or
            any(len(np.unique(col))!=len(chain) for col in chain.T)):
        raise ValueError("Check ordered contour and step count")
    left,right = np.full((2,count),-1,int)
    a,b,c = chain.astype(int).T
    left[b],right[b] = a,c
    if np.any((right[a]>=0)&(right[a]!=b)) or np.any((left[c]>=0)&(left[c]!=b)):
        raise ValueError("Mismatched contour neighbours")
    result = np.column_stack((a,b,c))
    for _ in range(steps-1):
        a,b,c = result.T
        a,c = left[a],right[c]
        use = (a>=0)&(c>=0)&(a!=b)&(a!=c)&(b!=c)
        result = np.column_stack((a[use],b[use],c[use]))
        if not len(result):
            raise ValueError("No complete contour at this span")
    return result


def offsets(xy,chain):
    """Difference to the line between endpoints, interpolated by projected length."""
    if xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all():
        raise ValueError("Expected finite projected coordinates")
    a,b = np.linalg.norm(np.diff(xy[chain],axis=1),axis=2).T
    if np.any(np.minimum(a,b)<1.e-10):
        raise ValueError("Coincident projected contour points")
    t = a/(a+b)
    coeff = np.column_stack((t-1.,np.ones(len(t)),-t))
    return sparse.csr_matrix((coeff.ravel(),chain.ravel(),np.arange(0,coeff.size+3,3)),
                             shape=(len(chain),len(xy)))


@dataclass
class Guard:
    body: object
    operator: object
    threshold: np.ndarray
    gain: float

    @property
    def camera(self):
        return self.body.camera

    @property
    def start(self):
        return self.body.start

    def evaluate(self,w,full):
        base = self.body.evaluate(w,full)
        residual = self.operator@w
        delta = np.sign(residual)*np.maximum(abs(residual)-self.threshold,0.)
        cost = .5*self.gain*(delta@delta)
        if not full:
            return base+cost
        active = self.operator[abs(residual)>self.threshold]
        value,gradient,hessian = base
        return (value+cost,gradient+self.gain*(self.operator.T@delta),
                hessian+self.gain*(active.T@active))


def guard(body,xy,chain,*,spans,gain,tolerance):
    """Leave small deviations alone. The units are inverse depth in pixels."""
    if (len(body.start)!=len(xy) or not np.isfinite([gain,tolerance]).all() or
            min(gain,tolerance)<0. or not spans or len(set(spans))!=len(spans)):
        raise ValueError("Check contour coordinates, spans and penalties")
    blocks = [offsets(xy,stride(chain,len(xy),step)) for step in spans]
    threshold = np.concatenate([np.full(op.shape[0],tolerance*np.sqrt(step))
                                for step,op in zip(spans,blocks)])
    return Guard(body,sparse.vstack(blocks).tocsr(),threshold,gain)
