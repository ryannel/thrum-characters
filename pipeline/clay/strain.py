"""Bound the local displacement gradient without flattening the input shape."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from .volume import dot


def operator(v,tri):
    """Tangential gradient of a piecewise-linear vertex field, two rows per face."""
    a,b,c=v[tri].transpose(1,0,2)
    u,w=b-a,c-a
    l=np.linalg.norm(u,axis=1)
    twice=np.linalg.norm(np.cross(u,w),axis=1)
    if np.min(twice)<=1.e-10:
        raise ValueError('Degenerate source triangle')
    # In a local orthonormal frame u=(l,0), w=(r,h).
    r=dot(u,w)/l
    h=twice/l
    dx=np.array([-1.,1.,0.])/l[:,None]
    dy=(np.array([-1.,0.,1.])-r[:,None]*dx)/h[:,None]
    rows=np.stack((dx,dy),axis=1)
    G=sparse.csr_matrix((rows.ravel(),np.repeat(tri,2,axis=0).ravel(),
                         np.arange(0,rows.size+1,3)),shape=(2*len(tri),len(v)))
    mass=np.bincount(tri.ravel(),np.repeat(twice/6,3),minlength=len(v))
    return G,mass


def limit(v,tri,move,locked=None,bound=.65):
    """A gradient norm below one precludes local orientation reversal.
    Penalise only offending differences, holding all locked vertices fixed.
    The penalty is on the proposed displacement, never on the facial geometry.
    """
    if not 0<bound<1:
        raise ValueError('Expected a displacement gradient bound in (0,1)')
    G,mass=operator(v,tri)
    if locked is None:
        locked=np.zeros(len(v),bool)
    def gradients(u):
        return np.linalg.norm((G@u).reshape(-1,6),axis=1)
    initial=gradients(move)
    flagged=initial>bound
    size=mass[tri].mean(1)
    # Mass*length^2 scales like area squared, so the solve is unit-independent.
    weight=np.zeros(len(tri))
    result=move.copy()
    for _ in range(12):
        if not np.any(flagged):
            break
        weight[flagged]=np.maximum(size[flagged]**2,4*weight[flagged])
        active=weight>0
        ids=np.unique(tri[active])
        ids=ids[~locked[ids]]
        if not len(ids):
            break
        L=G[active.repeat(2)]
        P=L[:,ids].T.multiply(weight[active].repeat(2)).tocsr()
        K=sparse.diags(mass[ids])+P@L[:,ids]
        result[ids]=move[ids]-spsolve(K.tocsc(),P@(L@move))
        flagged=gradients(result)>bound
    return result,dict(before=float(initial.max()),after=float(gradients(result).max()),
                       constrained=int((weight>0).sum()))
