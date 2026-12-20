"""Coupled range and relief fitting on a surface with moving first hits.

Use the same barycentric plane derivatives as fusion. A blur of an increment
depends on many triangles. Apply that part of the Hessian as an operator,
with the absolute range, tangent, constraint and stiffness terms as a sparse
preconditioner. There are no per-tile offsets or fitted reference images.
"""
from dataclasses import dataclass, replace
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse import linalg

from . import fusion
from .rays import face_geometry


@dataclass(frozen=True)
class Precision:
    """Lengths in model units. Bands contain (physical sigma, error scale)."""
    absolute: float
    bands: tuple
    slopes: float = 0.
    grazing: float = 1./3.
    cell: float | None = None
    robust_cells: bool = True

    def __post_init__(self):
        if not self.bands or any(len(item)!=2 for item in self.bands):
            raise ValueError('Expected pairs of band radius and precision')
        sizes = [self.absolute, self.spacing, *[x for item in self.bands for x in item]]
        if (min(sizes)<=0 or not np.isfinite(sizes).all() or not 0<self.grazing<=1
                or not np.isfinite(self.slopes) or self.slopes<0):
            raise ValueError('Invalid range or relief precision')

    @property
    def spacing(self):
        return min(r for r,_ in self.bands) if self.cell is None else self.cell


def blur(a, sigma):
    return cv2.GaussianBlur(a, (0,0), sigma, borderType=cv2.BORDER_CONSTANT)


class Filter:
    """Masked I − B and its adjoint on cells with unequal sample mass."""
    def __init__(self, mass, sigma):
        self.mass = mass
        self.sigma = sigma
        denominator = blur(mass, sigma)
        self.inv = np.divide(1., denominator, out=np.zeros_like(mass), where=mass>0.)

    def apply(self, x):
        return x-self.inv*blur(self.mass*x, self.sigma)

    def adjoint(self, x):
        return x-self.mass*blur(self.inv*x, self.sigma)


class Relief:
    """Block-average the residual and its derivative on exactly the same rays."""
    def __init__(self, J, error, mass, pixel, pitch, precision):
        self.J = J
        self.shape = mass.shape
        self.terms = []
        for radius, limit in precision.bands:
            band = Filter(mass, radius*pitch)
            e = band.apply(error)
            # IRLS for a Cauchy penalty at each measured uncertainty.
            weight = pixel*mass*(precision.absolute/limit)**2 / (1.+(e/limit)**2)
            self.terms.append((band, weight))
        self.rhs = self.backproject(error)

    def backproject(self, image):
        result = np.zeros_like(image)
        for band, weight in self.terms:
            result += band.adjoint(weight*band.apply(image))
        return self.J.T@result.ravel()

    def multiply(self, delta):
        return self.backproject((self.J@delta).reshape(self.shape))


def observation(vertices, faces, normals, planes, view, precision, occluder=None):
    """Build absolute and non-local rows on one camera's unmodified grid.

    The inverse cosine converts a displacement normal to a triangle into a
    change of range along a ray. Taper the unstable inverse near tangency.
    The two factors of absolute weight balance the two independent bands.
    A range disagreement can lower the fit weight. The score is independent.
    """
    h, bar, z = view.render(vertices, faces)
    visible = view.valid & (h>=0)
    if occluder is not None:
        other, _, depth = view.render(*occluder)
        visible &= ~((other>=0) & (depth>z))
    if not visible.any():
        raise ValueError('No common visible surface in '+view.name)
    i = h[visible]
    c = (normals@view.camera.R[2])[i]
    inv = 1./np.maximum(abs(c), precision.grazing)**2
    reliable = np.ones(len(i))
    if view.confidence is not None:
        reliable *= view.confidence[visible]
    if view.range_confidence is not None:
        reliable *= np.sqrt(view.range_confidence[visible])
    strength = np.zeros_like(z, dtype=float)
    strength[visible] = len(precision.bands)*inv*reliable
    scale = max(1., strength.max())
    absolute = replace(view, normal=None, confidence=strength/scale,
                       range_confidence=None, weight=view.weight*scale)
    settings = fusion.Settings(width=precision.absolute, slopes=precision.slopes)
    H, rhs, stats = fusion.moments(vertices, faces, normals, absolute, settings, occluder)
    if view.normal is not None and settings.slopes:
        tangent = replace(settings, use_depth=False)
        M, b, _ = fusion.moments(vertices, faces, normals, view, tangent, occluder)
        H += M
        rhs += b

    pitch = view.camera.scale
    stride = max(1, round(precision.spacing*pitch))
    height, width = (np.array(h.shape)+stride-1)//stride
    y, x = np.where(visible)
    idx = (y//stride)*width+x//stride
    size = int(height*width)
    w = abs(c)*reliable
    residual = view.z[visible].astype(float)-z[visible]
    if precision.robust_cells:
        # A first-hit jump can contaminate both the cell mean and every
        # high-pass neighbourhood which overlaps it. Bound its influence
        # before mixing samples. The original absolute rows stay active.
        w /= 1.+(residual/precision.absolute)**2
    den = np.bincount(idx, weights=w, minlength=size)
    mean = np.divide(w, den[idx], out=np.zeros_like(w), where=den[idx]>0.)
    error = np.bincount(idx, weights=mean*residual, minlength=size)
    b = bar[visible].astype(float)
    coeff = np.c_[1.-b.sum(1), b]*(mean*c*inv)[:,None]
    col = 3*i[:,None]+np.arange(3)
    gather = sparse.csr_matrix((coeff.ravel(), (idx.repeat(3), col.ravel())),
                               shape=(size,3*len(faces)))
    J = gather@planes
    J.eliminate_zeros()
    mass = den.reshape(height,width)
    relief = Relief(J, error.reshape(mass.shape), mass, view.weight/pitch**2, pitch/stride, precision)
    stats.update(cellPixels=stride, cells=int(np.count_nonzero(mass)), coefficients=J.nnz)
    return H, rhs, relief, stats


def increment(vertices, faces, views, maps, precision, *, prior=None, pull=None,
              constraints=(), occluder=None, rtol=.01, maxiter=60, damping=1.e-10):
    """Solve one relinearised system. A failed trial cannot update a model."""
    if not 0<rtol<1 or maxiter<1 or damping<=0 or not np.isfinite(damping):
        raise ValueError('Invalid conjugate gradient controls')
    n, _ = face_geometry(vertices, faces)
    planes = fusion.plane_rows(maps, faces, n)
    H = np.zeros((len(faces),3,3))
    b = np.zeros((len(faces),3))
    terms, stats = [], {}
    for view in views:
        if view.name in stats:
            raise ValueError('Duplicate camera '+view.name)
        m, g, term, info = observation(vertices,faces,n,planes,view,precision,occluder)
        H += m
        b += g
        terms.append(term)
        stats[view.name] = info
    if not terms:
        raise ValueError('Missing views')
    M = sparse.bsr_matrix((H,np.arange(len(faces)),np.arange(len(faces)+1)),
                          shape=(3*len(faces),3*len(faces)))
    A = planes.T@(M@planes)
    rhs = planes.T@b.ravel()
    if prior is not None:
        A += prior
    if pull is not None:
        rhs += pull
    for block, target, weight in constraints:
        if (not np.isfinite(weight).all() or np.any(weight<0)
                or not np.isfinite(target).all()):
            raise ValueError('Invalid constraint rows')
        W = block.multiply(weight[:,None])
        A += W.T@block
        rhs += W.T@target
    for term in terms:
        rhs += term.rhs
    peak = A.diagonal().max()
    if not np.isfinite(peak) or peak<=0:
        raise ValueError('No finite geometric support')
    A = A.tocsc()
    A.setdiag(A.diagonal()+peak*damping)
    history = dict(views=stats, iterations=0, relativeResidual=0.)
    if not np.any(rhs):
        return np.zeros_like(rhs), history

    def multiply(x):
        result = A@x
        for term in terms:
            result += term.multiply(x)
        return result

    def record(_):
        history['iterations'] += 1

    factor = linalg.splu(A,permc_spec='MMD_AT_PLUS_A')
    op = linalg.LinearOperator(A.shape,matvec=multiply,dtype=float)
    precondition = linalg.LinearOperator(A.shape,matvec=factor.solve,dtype=float)
    x, code = linalg.cg(op,rhs,rtol=rtol,maxiter=maxiter,M=precondition,callback=record)
    if code or not np.isfinite(x).all():
        raise ValueError('Relative solve failed to converge')
    history['relativeResidual'] = float(np.linalg.norm(multiply(x)-rhs)/np.linalg.norm(rhs))
    return x, history



def solve(vertices, faces, views, maps, precision, *, iterations=20, rtol=1.e-6):
    """Trust-limited coupled solve for independent controls, without an anatomy prior.

    A changing silhouette can trap an unrestricted step on the wrong side
    of a depth discontinuity. Re-render actual ranges after each trial and
    require a decrease of the same bounded range loss as optimize.solve.
    """
    from .optimize import loss
    views = tuple(views)
    if not views or iterations<1 or len({o.name for o in views})!=len(views):
        raise ValueError('Expected positive iteration count and distinct views')
    v = np.asarray(vertices,float).copy()
    cost,by_view = loss(v,faces,views,precision.absolute)
    damping = 1./16.
    history = []
    for _ in range(iterations):
        step = dict(before=cost,byView=by_view,damping=damping,maxStep=0.,trials=[])
        history.append(step)
        if not cost:
            break
        x,system = increment(v,faces,views,maps,precision,rtol=rtol,damping=damping)
        delta = fusion.apply(maps,x)
        peak = float(np.linalg.norm(delta,axis=1).max())
        step.update(unboundedStep=peak,system=system)
        if not peak:
            break
        radius = max(precision.absolute,*(r['rangeP95'] for r in system['views'].values()))
        gain = min(1.,radius/peak)
        for _ in range(7):
            trial = v+gain*delta
            value,summary = loss(trial,faces,views,precision.absolute)
            step['trials'].append(dict(gain=gain,cost=value))
            if value<cost:
                v,cost,by_view = trial,value,summary
                damping = max(1.e-10,damping/4.)
                step.update(after=value,maxStep=gain*peak)
                break
            gain *= .5
        else:
            if damping>=1.:
                break
            damping *= 4.
    return v,history

