"""Second differences of motion weighted by the scatter of measured directions."""
import numpy as np
from scipy import sparse
from depth.shell.screen import lowpass


def coherent(normals, mask, sigma, angle):
    """High on constant input and low near a break in the measured normals."""
    if sigma <= 0. or angle <= 0.:
        raise ValueError("Invalid normal neighbourhood")
    avg = lowpass(normals, mask, sigma)
    # Mean squared vector distance to the local mean for unit directions.
    variance = np.maximum(0., 1. - np.sum(avg * avg, -1))
    value = angle**2 / (angle**2 + variance)
    return np.where(mask, value, 0.)


def curvature(x, t, axis, strength, length):
    """Penalize a bend in the update, not in the original shape.

    Use a cotangent stiffness L and the barycentric mass M. The penalty
    is length² ∫ strength |Δsurface(δx)|². Compute Lᵀ M⁻¹ L once, then
    contract with the dot products of the allowed motion axes. Translation
    costs nothing. Separate connected components never share a stencil.
    """
    if (strength.shape != (len(x),) or axis.shape != x.shape or length <= 0.
            or not np.isfinite(strength).all() or (strength < 0.).any()):
        raise ValueError("Invalid curvature constraint")
    weights = np.empty(t.shape, 'f')
    mass = np.zeros(len(x), 'f')
    for start in range(0, len(t), 120000):
        sl=slice(start,start+120000)
        tri=t[sl]
        corners = np.float64(x[tri.T])
        p,q,r=corners
        area = np.linalg.norm(np.cross(q-p,r-p),axis=1)
        if not (area > 0.).all():
            raise ValueError("Zero-area triangle")
        for i in range(3):
            a,b,c = corners[i], corners[(i+1)%3], corners[(i+2)%3]
            weights[sl,i] = np.einsum("ij,ij->i", a-c,b-c) / (2.*area)
            np.add.at(mass, tri[:,i], area/6.)
    if np.min(mass) <= 0.:
        raise ValueError("Isolated vertex")
    off = sparse.coo_matrix((-weights.ravel(),(t.ravel(),np.roll(t,-1,axis=1).ravel())),
                            shape=(len(x),len(x))).tocsr()
    L = off + off.T
    L.setdiag(-L.sum(1).A1)
    scale = np.float32((length**2)*strength/mass)
    H = (L.T @ L.multiply(scale[:,None])).tocsr()
    for start in range(0,len(x),24000):
        last=min(start+24000,len(x))
        sl=slice(H.indptr[start],H.indptr[last])
        i = np.repeat(np.arange(start,last),np.diff(H.indptr[start:last+1]))
        H.data[sl] *= np.einsum("ij,ij->i",axis[i],axis[H.indices[sl]])
    return H

