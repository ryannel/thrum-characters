"""Resolve two visible lips of a cut without letting either pass through the other.

Coincident projected vertices have independent rays in the open mesh.
Optimise the farther inverse depth and the difference to the nearer one.
The only coupling across a cut is the lower bound on that difference.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from . import layers, projective, turns


@dataclass(frozen=True)
class Options:
    inner: float = 7.5
    reach: float = 12.
    screen: float = .003
    keep: float = .25
    minimum: float = .12
    direction: float = 0.
    steps: int = 0

    def __post_init__(self):
        if (not all(np.isfinite(v) for v in vars(self).values()) or
                not 0.<self.inner<self.reach or self.screen<=0. or self.minimum<=0.
                or not 0.<self.keep<=1. or self.direction<0. or not isinstance(self.steps,int)
                or self.steps<0 or (self.direction>0.)!=(self.steps>0)):
            raise ValueError("Check distance, order and normal weights")


def twins(chart,boundary,tol=.001):
    """Match only distinct vertices at the same projected position on open edges."""
    if (chart.ndim!=2 or chart.shape[1]!=3 or not np.isfinite(chart).all() or
            boundary.shape!=(len(chart),) or boundary.dtype!=bool or not 0.<tol<np.inf):
        raise ValueError("Check projected geometry")
    row = np.flatnonzero(boundary)
    linked = row[cKDTree(chart[row,:2]).query_pairs(tol,output_type="ndarray")]
    if (not len(linked) or len(np.unique(linked))!=linked.size or
            np.any(chart[linked[:,0],2]==chart[linked[:,1],2])):
        raise ValueError("Each split needs two distinct sides with an initial order")
    order = np.argsort(chart[linked,2],axis=1)
    return np.take_along_axis(linked,order,axis=1)


def one_side(centres,mid,radius=1.):
    """Return original query positions and the alternative on the same visible side.

    Estimate the tangent of an existing projected cut from its close neighbours.
    No continuation around an endpoint or into a corner of two cuts. The caller
    still has to verify support at the original and alternative coordinates.
    """
    if (centres.ndim!=2 or mid.ndim!=2 or centres.shape[1]!=2 or mid.shape[1]!=2 or len(mid)<9
            or not np.isfinite(centres).all() or not np.isfinite(mid).all() or not 0.<radius<np.inf):
        raise ValueError("Check positions at the contact")
    tree = cKDTree(mid)
    _,ids = tree.query(mid,k=9)
    patch = mid[ids]-mid[ids].mean(axis=1,keepdims=True)
    sizes,directions = np.linalg.eigh(patch.transpose(0,2,1)@patch)
    d,index = tree.query(centres)
    axis = directions[index,:,0]
    offset = centres-mid[index]
    across = (offset*axis).sum(1)
    along = np.abs(offset[:,0]*axis[:,1]-offset[:,1]*axis[:,0])
    a,b = sizes[index].T
    use = (d<radius+.25)&(along<.32)&(np.abs(across)<radius)&(b>25*a)
    query = centres.copy()
    query[use] += axis[use]*(radius*np.sign(across[use])-across[use])[:,None]
    return query,use


def ordered(matrix,rhs,pairs,gap,floor):
    """A step at the far vertex translates both. A step at the near changes the gap."""
    m = len(rhs)
    if (pairs.ndim!=2 or pairs.shape[1]!=2 or not len(pairs) or pairs.dtype.kind not in "iu"
            or len(np.unique(pairs))!=pairs.size or pairs.min()<0 or pairs.max()>=m
            or gap.shape!=(len(pairs),) or gap.shape!=floor.shape or not np.all(gap>0.)
            or not np.all(floor>0.) or not np.isfinite([gap,floor]).all()):
        raise ValueError("Check paired degrees of freedom")
    far,near = pairs.T
    T = sparse.eye(m,format="csr")+sparse.csr_matrix((np.ones(len(near)),(near,far)),shape=(m,m))
    lower = np.full(m,-np.inf)
    lower[near] = floor-gap
    return T@layers.bounded_system(T.T@matrix@T,T.T@rhs,lower,np.full(m,np.inf))


def matrix(n,faces,lap,force):
    i,j = (np.broadcast_to(z,lap.shape).ravel() for z in (faces[:,:,None],faces[:,None,:]))
    rhs = np.bincount(faces.ravel(),weights=force.ravel(),minlength=n)
    return sparse.csr_matrix((lap.ravel(),(i,j)),shape=(n,n)),rhs


def fit(camera,chart,faces,target,boundary,measured,options=Options()):
    """Return edited indices and depths. Preserve the outside rim and all other rays."""
    n = len(chart)
    pairs = twins(chart,boundary)
    if (faces.shape!=target.shape or measured.shape!=(n,) or measured.dtype!=bool or
            not np.allclose(np.linalg.norm(target,axis=1),1.,atol=.00001)):
        raise ValueError("Check the measured directions")
    xy,z = chart[:,:2],chart[:,2]
    tree = cKDTree(xy[pairs].mean(axis=1))
    distance = tree.query(xy)[0]
    free = (distance<options.reach)&~boundary
    free[pairs] = True
    ids = np.flatnonzero(free)
    select = free[faces].any(axis=1)
    if not np.isin(ids,faces[select]).all():
        raise ValueError("Missing local faces")
    f = faces[select]
    coeff,area = projective.coefficients(xy,f,camera)
    start = projective.coordinates(camera,z)
    planes = projective.normals(coeff,start[f])[0]
    weight = turns.ramp(tree.query(xy[f].mean(axis=1))[0],options.inner,options.reach)
    desired = target[select]+weight[:,None]*(planes-target[select])
    length = np.linalg.norm(desired,axis=1)
    if length.min()<.1:
        raise ValueError("Opposed rays in the transition")
    desired /= length[:,None]
    # Start with a convex area-weighted perpendicular plane fit. The normal
    # derivative can vanish at an accidental wall, so retain this term.
    P = np.eye(3)-desired[:,:,None]*desired[:,None,:]
    rows = P@coeff
    delta = -(np.einsum("ijk,ik->ij",rows,start[f])+P[:,:,2])
    lap = (rows.transpose(0,2,1)@rows)*area[:,None,None]
    force = np.einsum("ikj,ik->ij",rows,delta)*area[:,None]
    base,rhs = matrix(n,f,lap,force)
    screen = options.screen*np.where(measured,1.,.01)+3.*turns.ramp(distance,options.inner,options.reach)**2
    base += sparse.diags(screen)
    slot = np.full(n,-1,int)
    slot[ids] = np.arange(len(ids))
    far,near = pairs.T
    gap = start[near]-start[far]
    floor = np.maximum(options.minimum,options.keep*gap)
    move = np.zeros(n)
    move[ids] = ordered(base[ids][:,ids],rhs[ids],slot[pairs],gap,floor)

    def cost(step):
        e = projective.penalty(coeff,(start+step)[f],desired,gain=0.,full=False)
        return (.5*(base@step)-rhs)@step+options.direction*area@e

    for _ in range(options.steps):
        _,grad,hess = projective.penalty(coeff,(start+move)[f],desired,gain=0.)
        gain = options.direction*area
        extra,res = matrix(n,f,hess*gain[:,None,None],-grad*gain[:,None])
        d = ordered((base+extra)[ids][:,ids],(rhs-base@move+res)[ids],slot[pairs],
                    gap+move[near]-move[far],floor)
        prev = cost(move)
        for rate in (1.,.5,.25,.125,.0625):
            trial = move.copy()
            trial[ids] += rate*d
            if cost(trial)<prev:
                move = trial
                break
        else:
            break

    w = start+move
    divisor = camera.scale+camera.inverse_distance*w[ids]
    if not np.all(divisor>0.) or np.any(w[near]-w[far]<floor-1.e-7):
        raise ValueError("View order violation")
    return ids,w[ids]/divisor
