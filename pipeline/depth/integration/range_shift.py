"""One broad log-height correction for a detailed open sheet.

Treat depth disagreements as votes on an *increment*. Keep the old surface
at its original resolution. Restrict changes of slope using all incident
triangles, including those between measured rays.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

from . import broad, patches, ray_height


@dataclass(frozen=True)
class Options:
    share: float = .55     # fraction of the range vote from the first reading
    knee: float = .6       # all local lengths are in reference-plane pitches
    reach: float = 4.
    slopes: float = .1
    penalty: float = 150.
    direct: bool = False
    protect: bool = True
    local: bool = True

    def __post_init__(self):
        if not (0.<=self.share<=1. and 0.<self.knee<np.inf and 0.<self.reach<np.inf
                and 0.<=self.slopes<=1. and 0.<self.penalty<np.inf):
            raise ValueError("Check range and slope weights")


def pressure(first, repeat, options):
    """Return displacement and precision, both at the incoming surface."""
    if options.direct:
        correction = repeat+np.clip((first-repeat)*options.share,-.75,.75)
        return correction.clip(-1.,1.),np.ones_like(first)

    def vote(delta):
        distance = np.maximum(0.,np.abs(delta)-.65)
        influence = 1./(1.+(distance/options.knee)**2)
        return distance*np.sign(delta)*influence,influence*(distance>0.)

    a,u = vote(first)
    b,v = vote(repeat)
    t = options.share
    # The additional tenth is a zero vote from the incoming surface.
    strength = t*u+(1.-t)*v+.1
    return (t*a+(1.-t)*b)/strength,strength


def minimize(matrix, rhs, guard, penalty):
    """Quadratic increment and one-sided angular penalty in coefficient space."""
    state = np.zeros(len(rhs))
    history = []
    for _ in range(4):
        value,g,h = guard.evaluate(state)
        value = value*penalty+state@(.5*(matrix@state)-rhs)
        if not history:
            history.append(float(value))
        direction = spsolve((matrix+h*penalty).tocsc(),rhs-matrix@state-g*penalty,
                            permc_spec="MMD_AT_PLUS_A")
        if not np.isfinite(direction).all():
            raise ValueError("Non-finite displacement")
        for power in range(6):
            trial = state+direction*2.**-power
            cost = trial@(.5*(matrix@trial)-rhs)+guard.evaluate(trial,False)*penalty
            if cost<value:
                history.append(float(cost))
                state = trial
                break
        else:
            break
    return state,history


def fit(camera,chart,faces,planes,vertex,z,first,repeated,normal,envelope,
        *,options=Options(),step=16,tight=None):
    """Sample the two depths once per original vertex, never on a new knot."""
    shape = z.shape
    if (z.ndim!=2 or not z.size or any(t.shape!=shape for t in (vertex,first,repeated,envelope))
            or normal.shape!=shape+(3,) or not np.isfinite(envelope).all()
            or np.min(envelope)<0. or np.max(envelope)>1. or not envelope.any()
            or chart.ndim!=2 or chart.shape[1]!=3 or not np.isfinite(chart).all()
            or faces.ndim!=2 or faces.shape[1]!=3 or not len(faces) or faces.dtype.kind not in "iu"
            or faces.min()<0 or faces.max()>=len(chart) or planes.shape!=(len(faces),3)):
        raise ValueError("Check range chart, samples and planes")
    use = envelope>0.
    y,x = np.nonzero(use)
    xy = np.column_stack((x,y))
    ids = vertex[use]
    n = normal[use]
    if (min(y.min(),x.min(),shape[0]-1-y.max(),shape[1]-1-x.max())<1
            or ids.dtype.kind not in "iu" or ids.min()<0 or ids.max()>=len(chart)
            or np.max(abs(chart[ids,:2]-xy))>.001 or np.max(abs(chart[ids,2]-z[use]))>1.e-5
            or not np.isfinite(n).all() or np.max(abs(np.linalg.norm(n,axis=1)-1.))>1.e-4):
        raise ValueError("A displacement needs measured interior rays")
    b = broad.lattice(xy,shape,step).multiply(envelope[use,None]).tocsr()
    columns = np.asarray(b.sum(0)).ravel()>1.e-5
    b = b[:,columns]
    if not b.shape[1]:
        raise ValueError("No active displacement knots")
    full,mean,old = [ray_height.encode(camera,a[use].astype(float))*camera.scale
                     for a in (first,repeated,z)]
    goal,weight = pressure(full-old,mean-old,options)
    c = (xy-camera.center)*camera.inverse_distance/camera.scale
    incidence = (n[:,2]-c[:,0]*n[:,0]+c[:,1]*n[:,1]).clip(.1,1.)
    weight *= incidence
    system = b.T@b.multiply(weight[:,None])
    rhs = b.T@(weight*goal)
    grid = np.full(shape,-1,int)
    grid[use] = np.arange(len(y))
    slope = n[:,:2]*[-1.,1.]/np.maximum(.17,incidence[:,None])
    stiff = sparse.eye(b.shape[1],format="csr")*.02
    target = np.zeros(b.shape[1])
    precision = np.zeros(len(y))
    readings = [n]
    if options.local and tight is not None:
        if tight.shape!=n.shape or not np.isfinite(tight).all():
            raise ValueError("Check the registered crop directions")
        readings.append(tight)
    if options.protect:
        # A depth artefact shared by both readings can still tilt a correct
        # plane. Increase slope resistance only on near-unanimous triangles.
        precision = 64.*patches.consensus(ids,planes,faces,n,n,1.)
    for axis in (0,1):
        right = grid[y+(axis==1),x+(axis==0)]
        i = np.flatnonzero(right>=0)
        j = right[i]
        change = b[j]-b[i]
        residual = .5*(slope[j,axis]+slope[i,axis])-(old[j]-old[i])
        cosine = np.minimum(incidence[i],incidence[j])
        reliability = cosine**2/(1.+(residual*cosine/.10)**2)
        penalty = 1.+np.minimum(precision[i],precision[j])
        stiff += change.T@change.multiply(penalty[:,None])
        target += change.T@(reliability*residual)

    def rows(index):
        # The increment is identically zero outside the active region.
        return b[np.maximum(0,index)].multiply((index>=0)[:,None])
    dx = .5*(rows(grid[y,x+1])-rows(grid[y,x-1]))
    dy = .5*(rows(grid[y+1,x])-rows(grid[y-1,x]))
    guard = patches.tilt(camera,xy,ids,planes,faces,readings,dx,dy)
    if not options.direct:
        guard.excess = np.minimum(guard.excess,np.deg2rad(.18))
    r2 = options.reach**2
    state,costs = minimize(system+r2*stiff,rhs+options.slopes*r2*target,guard,options.penalty*r2)

    # Evaluate the correction on the original fine vertices. A constant
    # increment in these coordinates preserves all plane directions.
    points = chart[:,:2]
    fade = ndimage.map_coordinates(envelope,points.T[::-1],order=1,mode="constant")
    moved = np.flatnonzero(fade>0.)
    offset = (broad.lattice(points[moved],shape,step)[:,columns]@state)*fade[moved]
    before = ray_height.encode(camera,chart[moved,2])
    out = ray_height.decode(camera,before+offset/camera.scale)
    return moved,out,dict(samples=len(x),knots=len(state),costs=costs)
