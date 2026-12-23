"""Fit a smooth *change* of log height on an already detailed camera chart.

A constant displacement in log height preserves normals for both a parallel
and a finite camera. Control tilt with the first variation of the angle to
each observation. No new height votes are inferred at subdivided vertices.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from scipy.special import expit

from . import broad, ray_height


def differential(camera, xy, planes, measured):
    """Angle and its two derivatives under an additive log-height gradient.

    A sensor pitch is 1/scale at the reference plane. If g is the gradient
    of the change in pitch units, a plane n becomes the unit direction of
    n + q (-gx, gy, -dot(c,g)), q = nz - cx nx + cy ny. At an exact match
    use the zero subgradient. The separate slope prior is still active.
    """
    if (xy.ndim!=2 or xy.shape[1]!=2 or planes.shape!=measured.shape
            or planes.shape!=(len(xy),3) or not np.isfinite(xy).all()
            or any(not np.isfinite(n).all() or np.any(abs(np.linalg.norm(n,axis=1)-1.)>1.e-4)
                   for n in (planes,measured))):
        raise ValueError("Check rays and unit directions")
    c = (xy-camera.center)*camera.inverse_distance/camera.scale
    q = planes[:,2]-planes[:,0]*c[:,0]+planes[:,1]*c[:,1]
    cosine = np.einsum("ij,ij->i",planes,measured).clip(-1.,1.)
    angle = np.arccos(cosine)
    axis = planes*cosine[:,None]-measured
    grad = q[:,None]*(axis[:,:2]*[-1.,1.]-axis[:,2:]*c)
    return angle,grad/np.maximum(np.sin(angle),1.e-5)[:,None]


@dataclass
class Tilt:
    """Linearised angular budget for every plane at every measured corner."""
    owner: np.ndarray
    weight: np.ndarray
    slope: np.ndarray
    excess: np.ndarray
    dx: sparse.csr_matrix
    dy: sparse.csr_matrix

    def evaluate(self,alpha,derivatives=True):
        a,b = self.slope.T
        i = self.owner
        change = (self.dx@alpha)[i]*a+(self.dy@alpha)[i]*b
        width = np.deg2rad(.2)
        r = (change+self.excess)/width
        hinge = width*np.logaddexp(r,0.)
        cost = .5*float(self.weight@(hinge**2))
        if not derivatives:
            return cost
        # Aggregate per sample before multiplying by the sparse basis.
        s = expit(r)
        h = self.weight*(s*s+hinge*s*(1.-s)/width)
        g = self.weight*hinge*s
        def pool(x):
            return np.bincount(i,x,minlength=self.dx.shape[0])
        def times(matrix,weights):
            return matrix.multiply(pool(weights)[:,None])
        gradient = self.dx.T@pool(g*a)+self.dy.T@pool(g*b)
        system = (self.dx.T@(times(self.dx,h*a*a)+times(self.dy,h*a*b))+
                  self.dy.T@(times(self.dx,h*a*b)+times(self.dy,h*b*b)))
        return cost,gradient,system


def tilt(camera,xy,vertex,planes,faces,readings,dx,dy):
    """Give each ray one vote even if its incident triangles were subdivided."""
    if (vertex.shape!=(len(xy),) or vertex.dtype.kind not in 'iu' or not len(xy)
            or len(np.unique(vertex))!=len(xy) or vertex.min()<0 or vertex.max()>faces.max()
            or dx.shape!=dy.shape or dx.shape[0]!=len(xy)
            or not readings or any(t.shape!=(len(xy),3) or not np.isfinite(t).all() for t in readings)):
        raise ValueError("Check measured vertex indices and slope basis")
    indices = np.full(int(faces.max())+1,-1,int)
    indices[vertex] = np.arange(len(vertex))
    corners = indices[faces]
    face,corner = np.where(corners>=0)
    owner = corners[face,corner]
    votes = []
    for field in readings:
        normals = field[owner]
        valid = np.linalg.norm(normals,axis=1)>.75
        ids = owner[valid]
        obs = normals[valid]
        obs = obs/np.linalg.norm(obs,axis=1,keepdims=True)
        theta,j = differential(camera,xy[ids],planes[face[valid]],obs)
        votes.append((ids,j,theta))
    i,grad,theta = (np.concatenate(items) for items in zip(*votes,strict=True))
    degree = np.bincount(i,minlength=len(xy))
    if (degree==0).any():
        raise ValueError("No direction for an adjustable ray")
    # Do not let a large pre-existing error flatten a small feature.
    # Ask for at most 0.4 degrees of recovery in a single broad pass.
    excess = np.minimum(theta-np.deg2rad(4.5),np.deg2rad(.4))
    return Tilt(i,1./degree[i],grad,excess,dx,dy)


@dataclass
class Patch:
    basis: sparse.csr_matrix
    target: np.ndarray
    strength: np.ndarray
    quadratic: sparse.csr_matrix
    linear: np.ndarray
    guard: Tilt | None
    penalty: float

    def evaluate(self,alpha,derivatives=True):
        u = self.basis@alpha
        ku = self.quadratic@alpha
        g = ku-self.linear
        value = float(alpha@(.5*ku-self.linear))
        # Tolerance, then a soft L1 penalty. All lengths are in chart pitches.
        knee = .6
        e = u[None,:]-self.target
        excess = np.maximum(0.,abs(e)-.55)
        root = np.sqrt(1.+(excess/knee)**2)
        value += float((self.strength*(knee*knee*(root-1.))).sum())
        if self.guard is not None:
            wall = self.guard.evaluate(alpha,derivatives)
            value += self.penalty*(wall[0] if derivatives else wall)
        if not derivatives:
            return value
        w = self.strength/root
        g += self.basis.T@(w*excess*np.sign(e)).sum(axis=0)
        h = self.quadratic+self.basis.T@self.basis.multiply(w.sum(axis=0)[:,None])
        if self.guard is not None:
            g += self.penalty*wall[1]
            h = h+self.penalty*wall[2]
        return value,g,h

    def solve(self,passes=5):
        if type(passes) is not int or passes<1:
            raise ValueError("Invalid patch iteration count")
        state = np.zeros(self.basis.shape[1])
        history = []
        for _ in range(passes):
            previous,g,h = self.evaluate(state)
            if not history:
                history.append(previous)
            update = spsolve(h.tocsc(),g,permc_spec="MMD_AT_PLUS_A")
            if not np.isfinite(update).all():
                raise ValueError("Non-finite log-height correction")
            for i in range(10):
                trial = state-(.7*2.**-i)*update
                after = self.evaluate(trial,False)
                if after<previous:
                    break
            else:
                break
            state = trial
            history.append(after)
        return state,history


def consensus(vertex,planes,faces,normal,tight,limit):
    """High precision only when both maps and *all* incident planes agree."""
    if (tight is None or tight.shape!=normal.shape or not np.isfinite(tight).all() or
            not np.isfinite(limit) or limit<=0.):
        raise ValueError("Check normal comparison")
    ids = np.full(int(faces.max())+1,-1,int)
    ids[vertex] = np.arange(len(vertex))
    corners = ids[faces]
    i,j = np.where(corners>=0)
    owner = corners[i,j]
    lengths = np.linalg.norm(tight,axis=1)
    target = tight/np.maximum(lengths,1.e-6)[:,None]
    worst = np.einsum("ij,ij->i",target,normal)
    for field in (target,normal):
        cos = np.einsum("ij,ij->i",planes[i],field[owner])
        np.minimum.at(worst,owner,cos)
    angle = np.degrees(np.arccos(worst.clip(-1.,1.)))
    return np.where(lengths>.75,(1.-np.minimum(1.,angle/limit)**2)**2,0.)


def fit(camera,chart,faces,planes,vertex,z,first,repeated,normal,envelope,tight=None,*,
        step=16,length=7.,share=.55,protect=True,trust=0.):
    """Solve on measured chart centres, evaluate on arbitrary attached vertices.

    vertex[y,x] maps a chart sample to its vertex, or -1 off the sheet.
    tight is an optional additional direction on the active rays only.
    Neither the larger inspection window nor any withheld depth is required.
    """
    shape = z.shape
    envelope = np.asarray(envelope,dtype=float)
    if (z.ndim!=2 or not z.size or any(a.shape!=shape for a in (first,repeated,vertex,envelope))
            or normal.shape!=shape+(3,) or not np.isfinite(envelope).all()
            or np.min(envelope)<0. or np.max(envelope)>1. or not envelope.any()
            or chart.ndim!=2 or chart.shape[1]!=3 or not np.isfinite(chart).all()
            or faces.ndim!=2 or not len(faces) or faces.dtype.kind not in 'iu'
            or faces.shape[1]!=3 or planes.shape!=(len(faces),3)
            or faces.min()<0 or faces.max()>=len(chart) or length<=0.
            or not np.isfinite(length) or not 0.<share<1.):
        raise ValueError("Check displacement domain and sensor fields")
    active = envelope>0.
    use = ndimage.binary_dilation(active)
    y,x = np.nonzero(use)
    xy = np.column_stack((x,y))
    ids = vertex[use]
    if (min(y.min(),x.min(),shape[0]-y.max()-1,shape[1]-x.max()-1)<1 or
            ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>=len(chart) or
            np.max(abs(chart[ids,:2]-xy))>.001 or np.max(abs(chart[ids,2]-z[use]))>1.e-5 or
            not np.isfinite(normal[use]).all() or np.min(np.linalg.norm(normal[use],axis=1))<.75):
        raise ValueError("Displacement requires a measured one-sample collar")
    index = np.full(shape,-1,int)
    index[use] = np.arange(len(y))
    basis = broad.lattice(xy,shape,step).multiply(envelope[use,None]).tocsr()
    columns = np.asarray(basis.sum(0)).ravel()>1.e-5
    basis = basis[:,columns]
    if not basis.shape[1]:
        raise ValueError("No active knots")
    h = ray_height.encode(camera,z[use])*camera.scale
    target = np.stack([ray_height.encode(camera,a[use])*camera.scale-h for a in (first,repeated)])
    n = normal[use].astype(float)
    c = (xy-camera.center)*camera.inverse_distance/camera.scale
    den = n[:,2]-c[:,0]*n[:,0]+c[:,1]*n[:,1]
    strength = np.array([share,1.-share])[:,None]*den.clip(.15,1.)
    slopes = n[:,:2]*[-1.,1.]/np.maximum(.17,den[:,None])

    rigidity = np.zeros(len(xy))
    if trust:
        # Resist tilting a high-confidence edge. A constant change in
        # log height can still fit a different depth origin here.
        sub = active[use]
        rigidity[sub] = 64.*consensus(ids[sub],planes,faces,n[sub],tight,trust)

    # The change of slope along each edge has a weak directional target.
    # Limit the influence of a conflicting reading or a grazing incidence.
    quad = sparse.eye(basis.shape[1],format="csr")*.05+.04*(basis.T@basis)
    linear = np.zeros(basis.shape[1])
    for axis in (0,1):
        right = index[y+(axis==1),x+(axis==0)]
        left = np.flatnonzero(right>=0)
        right = right[left]
        diff = basis[right]-basis[left]
        q = np.minimum(den[left],den[right]).clip(.1,1.)
        desired = .5*(slopes[right,axis]+slopes[left,axis])-(h[right]-h[left])
        confidence = q*q/(1.+(desired*q/.13)**2)
        weight = 1.+np.minimum(rigidity[left],rigidity[right])
        quad += length**2*(diff.T@diff.multiply(weight[:,None]))
        linear += length**2*.2*(diff.T@(confidence*desired))

    guard = None
    if protect:
        select = active[use]
        i,j = y[select],x[select]
        dx = .5*(basis[index[i,j+1]]-basis[index[i,j-1]])
        dy = .5*(basis[index[i+1,j]]-basis[index[i-1,j]])
        readings = [n[select]] if tight is None else [n[select],tight]
        guard = tilt(camera,xy[select],ids[select],planes,faces,readings,dx,dy)
    job = Patch(basis,target,strength,quad,linear,guard,55.*length**2)
    state,history = job.solve()

    # Interpolate only the support taper. Evaluate the same spline at
    # every projected subvertex, with no interpolation of the relief.
    points = chart[:,:2]
    fade = ndimage.map_coordinates(envelope,points.T[::-1],order=1,mode="constant")
    moved = np.flatnonzero(fade>0.)
    offset = fade[moved]*(broad.lattice(points[moved],shape,step)[:,columns]@state)
    out = ray_height.decode(camera,ray_height.encode(camera,chart[moved,2])+offset/camera.scale)
    return moved,out,dict(samples=int(active.sum()),knots=len(state),costs=history)
