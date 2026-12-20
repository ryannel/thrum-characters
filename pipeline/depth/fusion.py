"""Linearise the *rendered* depth on source rays, including tangential motion.

On a triangle with unit normal n and barycentrics b, the differential at
a fixed pixel is dz = sum(b_i n.du_i)/(n.ray). Use the equivalent plane
row, multiplying both sides by incidence. This stays finite at silhouettes.
Accumulate the 3x3 moments of all the pixels hitting each triangle before
applying a (possibly subdivided) rig basis. No body part, camera name, or
model unit is assumed here.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from .rays import face_geometry, smooth_image


@dataclass(frozen=True)
class Settings:
    use_depth: bool = True
    width: float = np.inf   # Cauchy half-weight in model units
    power: float = 1.       # 0.5 for pseudo-Huber, 1 for Cauchy
    detail: float = 0.      # local residual radius, in model units
    emphasis: float = 0.    # fraction of the load assigned to local detail
    slopes: float = 0.      # measured normal length scale in model units
    incidence: float = 0.   # extra cosine power beyond projected pixel density
    ridge: float = 1.e-10   # relative numerical damping

    def __post_init__(self):
        if not (self.width > 0 and .5 <= self.power <= 1. and 0 <= self.emphasis < 1 and self.slopes >= 0
                and self.detail >= 0 and self.incidence >= 0 and self.ridge > 0):
            raise ValueError('Invalid depth solver settings')


def basis(axes, stencil=None):
    """One scalar per control. Columns of the stencil are control vertices."""
    if stencil is None:
        return tuple(sparse.diags(a, format='csr') for a in axes.T)
    return tuple(stencil.multiply(a[None, :]).tocsr() for a in axes.T)


def apply(maps, x):
    return np.column_stack([m@x for m in maps])


def plane_rows(maps, t, n):
    """Project vertex displacements onto their incident face normals."""
    return sum(m[t.ravel()].multiply(a.repeat(3)[:, None]) for m, a in zip(maps, n.T)).tocsr()


def moments(v, t, n, view, settings, occluder=None):
    hit, bar, z = view.render(v, t)
    present = (hit >= 0) & view.valid
    occluded = 0
    if occluder is not None:
        # A rigid insert has no columns in the active basis. Its visible
        # pixels cannot move a surface behind it. Retain them in the audit.
        other, _, depth = view.render(*occluder)
        front = (other >= 0) & (depth > z)
        occluded = int(np.sum(present & front))
        present &= ~front
        del other, depth, front
    index = hit[present]
    if not len(index):
        raise ValueError('No common rays in '+view.name)
    w = np.empty((len(index), 3), float)
    w[:, 1:] = bar[present]
    w[:, 0] = 1.-w[:, 1:].sum(1)
    nz = n @ view.camera.R[2]
    cosine = nz[index]
    # Two-sided surfaces are supported. The sign cancels from the normal
    # equations, and is retained for the signed observation residual.
    err = view.z[present].astype(float)-z[present]
    height = err.copy()
    if settings.detail and settings.emphasis:
        # Split the difference on identical rays. Retain the absolute term
        # while increasing the relative authority of spatially local errors.
        residual = np.zeros_like(z)
        residual[present] = err
        low = smooth_image(residual, present, settings.detail*view.camera.scale)
        height -= settings.emphasis*low[present]
    pixel = view.weight/view.camera.scale**2
    weight = pixel*abs(cosine)**settings.incidence
    if view.confidence is not None:
        weight *= view.confidence[present]
    normal_weight = weight
    if view.range_confidence is not None:
        weight = weight*view.range_confidence[present]
    # A large range contradiction can be locally smooth. Bound its leverage
    # BEFORE subtracting the low band. Normals are a separate measurement.
    if settings.use_depth:
        weight = weight/(1+(err/settings.width)**2)**settings.power
    else:
        weight = np.zeros_like(weight)
    goal = height*cosine*weight
    info = dict(valid=int(view.valid.sum()), missing=int(view.valid.sum()-len(err)-occluded),
                occluded=occluded,
                pixels=int(len(err)), nonzero=int(np.count_nonzero(weight)),
                rangeMedian=float(np.median(abs(err))), rangeP95=float(np.percentile(abs(err), 95)),
                planeMedian=float(np.median(abs(err*cosine))), mass=float(weight.sum()))
    if not settings.use_depth:
        for key in ('rangeMedian','rangeP95','planeMedian'):
            del info[key]

    def reduce(x):
        return np.bincount(index, weights=x, minlength=len(t))

    rhs = np.column_stack([reduce(a*goal) for a in w.T])
    H = np.empty((len(t), 3, 3))
    for i in range(3):
        for j in range(i+1):
            H[:, i, j] = H[:, j, i] = reduce(w[:, i]*w[:, j]*weight)
    if view.normal is not None and settings.slopes:
        # First variation of tangent slope uses *differences* of normal
        # displacement. It has no authority over a uniform range offset.
        seen = view.normal[present] @ view.camera.R
        agree = np.einsum('ij,ij->i', seen, n[index])
        confidence = normal_weight*np.clip(agree, 0., 1.)**2
        total = reduce(confidence)
        average = np.column_stack([reduce(a*confidence) for a in seen.T])
        for i, j in ((0, 1), (0, 2), (1, 2)):
            edge = v[t[:, j]]-v[t[:, i]]
            k = settings.slopes**2/(3*np.einsum('ij,ij->i', edge, edge))
            delta = -np.einsum('ij,ij->i', edge, average)*k
            rhs[:, i] -= delta
            rhs[:, j] += delta
            H[:, i, i] += total*k
            H[:, j, j] += total*k
            H[:, i, j] -= total*k
            H[:, j, i] -= total*k
    return H, rhs, info


def increment(v, t, views, maps, settings=Settings(), *, prior=None, pull=None,
              constraints=(), occluder=None):
    """Normal equations for a single step. Recompute visibility every step.

    prior is a stiffness on increments. pull permits a fixed rest penalty.
    Additional (matrix, target, weight) rows are supplied by the caller.
    """
    if not views:
        raise ValueError('Expected distinct observation names')
    n, _ = face_geometry(v, t)
    P = plane_rows(maps, t, n)
    H = np.zeros((len(t), 3, 3))
    b = np.zeros((len(t), 3))
    stats = {}
    for view in views:
        if view.name in stats:
            raise ValueError('Expected distinct observation names')
        h, g, stats[view.name] = moments(v, t, n, view, settings, occluder)
        H += h
        b += g
    if not stats:
        raise ValueError('Expected observations')
    matrix = sparse.bsr_matrix((H, np.arange(len(t)), np.arange(len(t)+1)),
                               shape=(3*len(t), 3*len(t)))
    A = P.T @ (matrix @ P)
    rhs = P.T @ b.ravel()
    if prior is not None:
        A += prior
    if pull is not None:
        rhs += pull
    for block, target, weight in constraints:
        W = block.multiply(np.asarray(weight)[:, None])
        A += W.T @ block
        rhs += W.T @ target
    peak = A.diagonal().max()
    if peak <= 0 or not np.isfinite(peak):
        raise ValueError('No finite geometric support')
    A = A.tocsc()
    A.setdiag(A.diagonal()+peak*settings.ridge)
    x = spsolve(A, rhs)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite depth increment')
    return x, stats


def solve(v, t, views, maps, *, iterations=16, stop=0., settings=Settings(), prior=None):
    """Unconstrained version for models without anatomical or rig guards."""
    points = v.copy()
    steps = []
    for _ in range(iterations):
        x, stats = increment(points, t, views, maps, settings, prior=prior)
        delta = apply(maps, x)
        peak = float(np.linalg.norm(delta, axis=1).max())
        steps.append(dict(maxStep=peak, views=stats))
        if peak <= stop:
            break
        points += delta
    return points, steps
