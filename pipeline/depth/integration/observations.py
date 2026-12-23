"""Additional camera observations on an existing open projected surface.

Evaluate an axial depth at its own pixel centre even when it lies between
vertices. Positions interpolate in inverse depth. The angle of a plane to
the viewing ray remains defined on steep slopes and finite at tangency.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from . import projective


def incidence(camera,pixels,directions):
    """Cosine toward the camera at each pixel. Positive is front-facing."""
    if (pixels.ndim!=2 or pixels.shape[1]!=2 or directions.shape!=(len(pixels),3)
            or not np.isfinite(pixels).all() or not np.isfinite(directions).all()):
        raise ValueError("Check lens positions and normals")
    norm = np.linalg.norm(directions,axis=1)
    if np.any(norm<1.e-10):
        raise ValueError("Missing surface direction")
    xy = (pixels-camera.center)*[-1.,1.]*(camera.inverse_distance/camera.scale)
    ray = np.column_stack((xy,np.ones(len(xy))))
    return projective.dot(ray,directions)/(norm*np.linalg.norm(ray,axis=1))


def barycentric(triangle,pixels):
    """Compute affine screen weights. A point on a shared edge is valid."""
    if (pixels.ndim!=2 or pixels.shape[1]!=2 or triangle.shape!=(len(pixels),3,2)
            or not np.isfinite(triangle).all() or not np.isfinite(pixels).all()):
        raise ValueError("Check projected samples")
    a,b,c = np.moveaxis(triangle.astype(float),1,0)
    def cross(u,v):
        return u[:,0]*v[:,1]-u[:,1]*v[:,0]
    det = cross(b-a,c-a)
    if not np.all(np.abs(det)>1.e-10):
        raise ValueError("Degenerate projected triangle")
    j = cross(pixels-a,c-a)/det
    k = cross(b-a,pixels-a)/det
    weights = np.column_stack((1.-j-k,j,k))
    if np.any(weights<-.002):
        raise ValueError("Sample outside its triangle")
    return weights


@dataclass
class Ranges:
    """Independent robust height terms at the original camera rays."""
    base: object
    vertices: np.ndarray
    bary: np.ndarray
    depths: np.ndarray
    weights: np.ndarray
    width: float

    @property
    def camera(self):
        return self.base.camera

    @property
    def start(self):
        return self.base.start

    def evaluate(self,w,full):
        prior = self.base.evaluate(w,full)
        if not full and not np.isfinite(prior):
            return np.inf
        q = projective.dot(w[self.vertices],self.bary)
        den = self.camera.scale+self.camera.inverse_distance*q
        if not np.all(den>0.):
            if full:
                raise ValueError("Invalid sampled depth")
            return np.inf
        residual = (q/den-self.depths)/self.width
        root = np.hypot(1.,residual)
        extra = self.weights@(root-1.)
        if not full:
            return prior+extra
        loss,rhs,gram = prior
        jac = self.bary*(self.camera.scale/(self.width*den**2))[:,None]
        # Robust influence is bounded. An inconsistent reading can still
        # affect the result without imposing a hard bound on the height.
        influence = self.weights/root
        grad = jac*(influence*residual)[:,None]
        rhs = rhs+np.bincount(self.vertices.ravel(),grad.ravel(),len(w))
        blocks = jac[:,:,None]*jac[:,None,:]*influence[:,None,None]
        i = np.broadcast_to(self.vertices[:,:,None],blocks.shape)
        j = np.broadcast_to(self.vertices[:,None,:],blocks.shape)
        added = sparse.coo_matrix((blocks.ravel(),(i.ravel(),j.ravel())),shape=gram.shape)
        return loss+extra,rhs,gram+added.tocsr()


def observe(base,xy,vertices,pixels,depths,weights,*,width=.001):
    n = len(depths)
    if (xy.shape!=(len(base.start),2) or not n or vertices.shape!=(n,3) or
            vertices.dtype.kind not in "iu" or vertices.min()<0 or vertices.max()>=len(xy)
            or pixels.shape!=(n,2) or depths.shape!=(n,) or weights.shape!=(n,)
            or width<=0 or not np.isfinite(width) or not np.isfinite(depths).all()
            or np.any(depths*base.camera.inverse_distance>=1.)
            or not np.isfinite(weights).all() or (weights<0.).any()):
        raise ValueError("Check range readings, weights and sample points")
    return Ranges(base,vertices,barycentric(xy[vertices],pixels),depths,weights,width)

def touching(faces,owner,bary,*,tolerance=.0005):
    """Split one observation across its incident faces, including exact edge ties.

    Shared vertices identify connectivity. Distinct vertices projected to the
    same pixel on the far bank cannot take a vote from the visible surface.
    """
    if (faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "iu" or not len(faces)
            or owner.ndim!=1 or owner.dtype.kind not in "iu" or not len(owner)
            or owner.min()<0 or owner.max()>=len(faces) or bary.shape!=(len(owner),3)
            or not np.isfinite(bary).all() or not 0<=tolerance<1./3.
            or bary.min()<-.002 or not np.allclose(bary.sum(axis=1),1.,rtol=0.,atol=1.e-10)
            or faces.min()<0 or np.any(np.diff(np.sort(faces),axis=1)==0)):
        raise ValueError("Check incident triangle locations")
    keep=bary>tolerance
    ids=faces[owner]
    # Use compact indices for the local patch, regardless of original vertex numbers.
    unique,labels=np.unique(faces,return_inverse=True)
    table=labels.reshape(-1,3)
    incidence=sparse.csr_matrix((np.ones(faces.size,np.int32),
        (np.repeat(np.arange(len(faces)),3),table.ravel())),shape=(len(faces),len(unique)))
    row,k=np.nonzero(keep)
    select=sparse.csr_matrix((np.ones(len(row),np.int32),(row,table[owner[row],k])),
                             shape=(len(ids),len(unique)))
    hits=(select@incidence.T).tocoo()
    exact=hits.data==keep.sum(axis=1)[hits.row]
    row,face=hits.row[exact],hits.col[exact]
    order=np.lexsort((face,row))
    row,face=row[order],face[order]
    count=np.bincount(row,minlength=len(ids))
    if not count.all():
        raise ValueError("Missing surface under original ray")
    return row,face,1./count[row]


@dataclass
class Directions:
    """Compare visible planes to an extra direction independently of depth."""
    base: object
    vertices: np.ndarray
    matrix: np.ndarray
    target: np.ndarray
    weights: np.ndarray
    width: float

    @property
    def camera(self):
        return self.base.camera

    @property
    def start(self):
        return self.base.start

    def evaluate(self,w,full):
        prior=self.base.evaluate(w,full)
        if not full and not np.isfinite(prior):
            return np.inf
        term=projective.penalty(self.matrix,w[self.vertices],self.target,gain=0.,full=full)
        # 2*(1-cosine) is squared chord length. Bound the contribution of
        # individual angular outliers independently of their range errors.
        chord2=2.*(term[0] if full else term)
        root=np.sqrt(1.+chord2/self.width**2)
        extra=self.weights@(chord2/(root+1.))
        if not full:
            return prior+extra
        value,rhs,system=prior
        influence=self.weights/root
        grad=term[1]*influence[:,None]
        rhs=rhs+np.bincount(self.vertices.ravel(),grad.ravel(),len(w))
        blocks=term[2]*influence[:,None,None]
        i=np.broadcast_to(self.vertices[:,:,None],blocks.shape)
        j=np.broadcast_to(self.vertices[:,None,:],blocks.shape)
        extra_system=sparse.coo_matrix((blocks.ravel(),(i.ravel(),j.ravel())),shape=system.shape)
        return value+extra,rhs,system+extra_system.tocsr()


def directions(base,xy,triangles,targets,weights,*,degrees=5.):
    """A robust chord cost on each visible supporting triangle in camera space."""
    if (xy.shape!=(len(base.start),2) or targets.shape!=(len(triangles),3)
            or not np.isfinite(targets).all() or weights.shape!=(len(triangles),)
            or not np.isfinite(weights).all() or (weights<0.).any() or not 0.<degrees<90.):
        raise ValueError("Check direction and influence arrays")
    n=np.linalg.norm(targets,axis=1)
    if np.any(n<1.e-10):
        raise ValueError("Missing direction")
    matrix,_=projective.coefficients(xy,triangles,base.camera)
    width=2.*np.sin(.5*np.deg2rad(degrees))
    return Directions(base,triangles,matrix,targets/n[:,None],weights,width)
