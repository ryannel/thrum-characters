"""Fit depths and camera-space directions on actual projected triangles.

For axial height z towards the eye, use the inverse-depth coordinate
w = s z/(1-k z), in pixels at reference scale s, with inverse distance k.
Interpolate w on the triangle as a x + b y + c, with x and y measured right
and down from the principal point. Its unnormalised camera normal is exactly
(-a, b, 1 + k c/s). The expression includes the parallel limit. It works on
arbitrary projected triangles, independently of diagonal and sampling pitch.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .angular import excess
from .ray_height import _distance


def coordinates(camera, z):
    """Metres to affine inverse-depth samples, one per vertex."""
    k = _distance(camera)
    a = np.asarray(z,dtype=float)
    if not np.isfinite(a).all() or np.any(k*a>=1.):
        raise ValueError("Surface must be in front of the camera")
    return camera.scale*a/(1.-k*a)


def dot(a,b):
    return np.einsum("...i,...i->...",a,b)


def coefficients(xy, faces, camera):
    """Return each plane's linear map from three heights to a normal, and area."""
    k = _distance(camera)/camera.scale
    if (xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all() or
            faces.ndim!=2 or faces.shape[1]!=3 or not len(faces) or faces.dtype.kind not in "iu" or
            faces.min()<0 or faces.max()>=len(xy)):
        raise ValueError("Check screen coordinates and triangle indices")
    x,y = np.moveaxis((xy-camera.center)[faces],-1,0)
    u,v = x[:,1]-x[:,0],y[:,1]-y[:,0]
    r,t = x[:,2]-x[:,0],y[:,2]-y[:,0]
    det = u*t-v*r
    if not np.all(det < -1.e-10):
        raise ValueError("Expected visible triangles with outward winding")
    ax = np.column_stack((t-v,-t,v))/det[:,None]
    ay = np.column_stack((r-u,-r,u))/det[:,None]
    az = x[:,:1]*ax-y[:,:1]*ay
    az[:,0] += 1.
    return np.stack((ax,ay,k*az),axis=1),-.5*det


def normals(matrix, w):
    q = np.einsum("ijk,ik->ij",matrix,w)
    q[:,2] += 1.
    length = np.sqrt(dot(q,q))
    if not np.all(length>1.e-10):
        raise ValueError("Degenerate projected tangent")
    return q/length[:,None],length


def penalty(matrix,w,target,*,knee=.002,gain=22.,full=True):
    """Chord loss with increasing bounded influence and positive GN curvature.

    Return the actual gradient and a Gauss-Newton matrix for each triangle.
    The constant third component of the plane must enter normalisation even
    though it drops out of the three derivatives.
    """
    n,length = normals(matrix,w)
    alignment = dot(n,target)
    e = 1.-alignment
    a = e/knee
    value = e + gain*(e-knee*np.arctan(a))
    if not full:
        return value
    weight = 1.+gain*a*a/(1.+a*a)
    extra = (2.*gain/knee)*a/(1.+a*a)**2
    grad = np.einsum("ijk,ij->ik",matrix,alignment[:,None]*n-target)/length[:,None]
    v = np.einsum("ijk,ij->ik",matrix,n)
    gram = np.einsum("ijk,ijl->ikl",matrix,matrix)
    gram -= v[:,:,None]*v[:,None,:]
    gram *= (weight/length**2)[:,None,None]
    gram += extra[:,None,None]*grad[:,:,None]*grad[:,None,:]
    return value,weight[:,None]*grad,gram


@dataclass
class Objective:
    """A fixed sheet, two range observations and one direction per face."""
    faces: np.ndarray
    matrix: np.ndarray
    area: np.ndarray
    target: np.ndarray
    start: np.ndarray
    reference: np.ndarray
    single: np.ndarray
    screen: np.ndarray
    camera: object
    motion: np.ndarray
    knee: float = .002
    gain: float = 22.

    def evaluate(self, w, full, chunk=131072):
        count = len(w)
        s = self.camera.scale
        den = 1.+self.camera.inverse_distance*w/s
        if not (den>0).all():
            if not full:
                return np.inf
            raise ValueError("Invalid inverse depth")
        z = w/den
        diff = z-self.reference
        # Field disagreement over 4 mm has an additional wall. A decoder
        # oscillation of small amplitude must never be treated as a crease.
        knee = s*.00125
        wall = s*.005
        root = np.sqrt(1.+(diff/knee)**2)
        outside,grad,curv = excess(z-self.single,s*.004,wall)
        value = float(np.sum(self.screen*(knee*knee*(root-1.)+
                      .0625*diff**4/wall**2+2.5*outside)))
        if full:
            rhs = self.screen*(diff/root+.25*diff**3/wall**2+2.5*grad)/den**2
            diag = self.screen*(1./root+.75*(diff/wall)**2+2.5*curv)/den**4
            blocks = np.empty((len(self.faces),3,3))
        for a in range(0,len(self.faces),chunk):
            block = slice(a,a+chunk)
            ids = self.faces[block]
            A = self.matrix[block]
            area = self.area[block]
            state = w[ids]
            loss = penalty(A,state,self.target[block],knee=self.knee,gain=self.gain,full=full)
            # Small motion penalty on the gradient of the edit, strongest
            # at grazing triangles. Zero for any constant offset in w.
            delta = np.einsum("ijk,ik->ij",A[:,:2],state-self.start[ids])
            reg = self.motion[block]
            term = loss[0] if full else loss
            value += float(area@(term+.5*reg*dot(delta,delta)))
            if full:
                g = loss[1]+reg[:,None]*np.einsum("ijk,ij->ik",A[:,:2],delta)
                rhs += np.bincount(ids.ravel(),(g*area[:,None]).ravel(),count)
                h = loss[2]+reg[:,None,None]*np.einsum("ijk,ijl->ikl",A[:,:2],A[:,:2])
                blocks[block] = area[:,None,None]*h
        if not full:
            return value
        i = np.broadcast_to(self.faces[:,:,None],blocks.shape)
        j = np.broadcast_to(self.faces[:,None,:],blocks.shape)
        matrix = sparse.coo_matrix((blocks.ravel(),(i.ravel(),j.ravel())),shape=(count,count)).tocsr()
        matrix.setdiag(matrix.diagonal()+diag)
        return value,rhs,matrix

    def solve(self, passes):
        w = self.start.copy()
        costs = []
        for _ in range(passes):
            value,rhs,system = self.evaluate(w,True)
            if not costs:
                costs.append(value)
            if np.max(np.abs(rhs))<1.e-10:
                break
            step = spsolve(system,rhs,permc_spec="MMD_AT_PLUS_A")
            del system
            if not np.isfinite(step).all():
                raise ValueError("Non-finite inverse depth update")
            for power in range(12):
                trial = w-step*(.5**power)
                after = self.evaluate(trial,False)
                if after < value:
                    break
            else:
                break
            costs.append(after)
            w = trial
            if value-after < 1.e-7*value:
                break
        return w/(self.camera.scale+self.camera.inverse_distance*w),costs


def objective(xy,faces,camera,start,reference,single,confidence,directions,*,length=.004,
              gain=22.,knee=.002,motion=.002):
    """Build the simultaneous fit. All positions are fixed in the image."""
    if (not np.isfinite([gain,knee,motion]).all() or gain<0 or min(knee,motion)<=0.
            or not np.isfinite(length).all() or np.any(np.asarray(length)<=0)
            or np.ndim(length)>0 and np.shape(length)!=(len(xy),)
            or any(t.shape!=(len(xy),) or not np.isfinite(t).all()
                   for t in (start,reference,single,confidence))
            or not (confidence>0).all()
            or directions.shape!=(len(faces),3) or not np.isfinite(directions).all()):
        raise ValueError("Check range, confidence, direction and physical length")
    matrix,area = coefficients(xy,faces,camera)
    norm = np.linalg.norm(directions,axis=1)
    if np.any(norm<1.e-6):
        raise ValueError("Missing surface direction")
    target = directions.astype(float)/norm[:,None]
    initial = coordinates(camera,start)
    slope = np.clip(target[:,2],0.,1.)
    screen = confidence/(camera.scale*length)**2
    return Objective(faces,matrix,area,target,initial,reference.astype(float)*camera.scale,
                     single.astype(float)*camera.scale,screen,camera,
                     motion+.025*(1.-slope)**2,knee,gain)
