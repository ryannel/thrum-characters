"""Reconcile axial readings by moving a whole neighbourhood along its rays.

Only the displacement is represented on the coarse lattice. A sharp turn
already present on neighbouring triangles is part of the starting surface.
All normal terms continue to operate on those actual triangles.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


def lattice(pixels, shape, step):
    """Cardinal cubic B-splines with two extra knots either side of the chart."""
    if (type(step) is not int or step<1 or len(shape)!=2 or min(shape)<1
            or pixels.ndim!=2 or pixels.shape[1]!=2 or not len(pixels)
            or not np.isfinite(pixels).all() or np.any(pixels<0)
            or np.any(pixels>=np.asarray(shape)[::-1])):
        raise ValueError("Check sample positions and knot spacing")
    size = np.asarray(shape)//step+5
    uv = pixels/step
    left = np.floor(uv).astype(np.int32)
    a = uv-left
    b = 1.-a
    terms = np.stack((b**3,(3*a-6.)*a**2+4.,(3*b-6.)*b**2+4.,a**3),axis=1)/6.
    weights = terms[:,:,1,None]*terms[:,None,:,0]
    indices = left[:,None,:]+np.arange(4,dtype=np.int32)[None,:,None]
    columns = indices[:,:,1,None]*size[1]+indices[:,None,:,0]
    ptr = np.arange(0,weights.size+16,16,dtype=np.int32)
    return sparse.csr_matrix((weights.ravel(),columns.ravel(),ptr),
                             shape=(len(uv),int(np.prod(size))))


def basis(xy, shape, free, step, fade=4.):
    """Keep the collar fixed and taper corrections near excluded samples."""
    if (free.dtype!=bool or free.shape!=(len(xy),) or not free.any()
            or not np.isfinite(fade) or fade<=0.):
        raise ValueError("Check allowed vertices and taper")
    uv = np.rint(xy).astype(int)
    weights = lattice(uv,shape,step)
    if np.max(np.abs(xy-uv))>.001:
        raise ValueError("The displacement lattice requires original sample positions")
    x,y = uv.T
    mask = np.zeros(shape,bool)
    mask[y,x] = free
    if mask.sum()!=free.sum() or np.any(mask[y,x]!=free):
        raise ValueError("Conflicting positions on the grid")
    distance = ndimage.distance_transform_edt(np.pad(mask,1))[y+1,x+1]
    weights = weights.multiply(np.minimum(1.,distance/fade)[:,None]).tocsr()
    weights.eliminate_zeros()
    return weights[:,np.asarray(weights.sum(axis=0)).ravel()>1.e-4]


@dataclass
class Intervals:
    """Two correlated depths with a tolerance and a Cauchy tail in metres."""
    prior: object
    first: np.ndarray
    repeated: np.ndarray
    strength: np.ndarray
    fraction: float = .65
    near: float = .0006
    knee: float = .0004

    def __post_init__(self):
        if (not 0.<self.fraction<1. or self.near<0. or self.knee<=0.
                or not np.isfinite([self.near,self.knee]).all()
                or any(x.shape!=self.prior.start.shape or not np.isfinite(x).all()
                       for x in (self.first,self.repeated,self.strength))
                or (self.strength<0.).any()):
            raise ValueError("Invalid pair of axial readings")

    def evaluate(self,w,full):
        base = self.prior.evaluate(w,full)
        if full:
            value,rhs,system = base
            diagonal = np.zeros_like(w)
        else:
            if not np.isfinite(base):
                return np.inf
            value = base
        camera = self.prior.camera
        s = camera.scale
        den = 1.+camera.inverse_distance*w/s
        height = w/den
        knee = s*self.knee
        for reading,mix in ((self.first,self.fraction),(self.repeated,1.-self.fraction)):
            delta = height-reading*s
            excess = np.maximum(0.,np.abs(delta)-s*self.near)
            weight = self.strength*mix
            square = (excess/knee)**2
            value += .5*knee**2*float(weight@np.log1p(square))
            if full:
                # The exact gradient and a positive reweighted local curvature.
                slope = weight/(1.+square)
                rhs += slope*np.sign(delta)*excess/den**2
                diagonal += slope*(excess>0.)/den**4
        if not full:
            return value
        system.setdiag(system.diagonal()+diagonal)
        return value,rhs,system


def solve(job, matrix, passes=4, stiffness=.05):
    """Fit the coefficients of the displacement in projective coordinates."""
    w = job.prior.start.copy()
    if (type(passes) is not int or passes<1 or not np.isfinite(stiffness) or stiffness<=0.
            or matrix.shape[0]!=len(w) or not matrix.shape[1]):
        raise ValueError("Invalid displacement problem")
    transposed = matrix.T.tocsr()
    u = np.zeros(matrix.shape[1])
    history = []
    for _ in range(passes):
        value,g,h = job.evaluate(w,True)
        start = value+.5*stiffness*(u@u)
        if not history:
            history.append(float(start))
        reduced = transposed@(h@matrix)
        reduced.setdiag(reduced.diagonal()+stiffness)
        update = spsolve(reduced.tocsc(),transposed@g+stiffness*u,permc_spec="MMD_AT_PLUS_A")
        if not np.isfinite(update).all():
            raise ValueError("Invalid displacement")
        d = matrix@update
        for power in range(12):
            trial = w-d*2.**-power
            next_u = u-update*2.**-power
            after = job.evaluate(trial,False)+.5*stiffness*(next_u@next_u)
            if after<start:
                break
        else:
            break
        history.append(float(after))
        w,u = trial,next_u
    camera = job.prior.camera
    return w/(camera.scale+camera.inverse_distance*w),history
