"""Move into the interior of all first-order descent inequalities when possible."""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import splu
from depth.continuation import project as closest


def project(A,rhs,goals):
    """Maximise the smallest cosine to a protected descent direction.

    Use the data-plus-stiffness metric. In its whitened coordinates, let
    p be the point of minimum norm in the convex hull of normalised descent
    directions. For every unit input direction u the projection inequality
    gives u.p >= p.p. The unit vector along p therefore attains the largest
    possible minimum directional cosine, ||p||. If p vanishes there is no
    strictly positive choice. Keep the original non-worsening projection.
    """
    factor=splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A')
    original=factor.solve(np.asarray(rhs,dtype=float))
    G=np.column_stack(goals)
    first=G.T@original
    record=dict(unconstrained=first.tolist(),projected=first.tolist())
    if not (first<0.).any():
        return original,record
    Y=factor.solve(G)
    norm2=np.einsum('ij,ij->j',G,Y)
    active=norm2>0.
    length=np.sqrt(norm2[active])
    Y0=Y[:,active]/length
    S=(G[:,active]/length).T@Y0
    S=.5*(S+S.T)
    n=len(S)
    guess=np.full(n,1./n)
    def energy(x):
        y=S@x
        return float(x@y)*.5,y
    result=minimize(energy,guess,jac=True,bounds=[(0.,1.)]*n,method='SLSQP',
        constraints=dict(type='eq',fun=lambda x: x.sum()-1.,jac=lambda x: np.ones_like(x)),
        options=dict(ftol=1.e-14,maxiter=10*n))
    alpha=result.x
    height=S@alpha
    radius2=float(alpha@height)
    if not result.success or height.min()<=0. or radius2<=np.finfo(float).eps*n**2:
        x,record=closest(A,rhs,goals)
        record['fallback']=str(result.message)
        return x,record
    scale=np.sqrt(float(original@rhs)/radius2)
    x=(Y0@alpha)*scale
    record.update(projected=(G.T@x).tolist(),weights=alpha.tolist(),minimumCosine=float(height.min()/np.sqrt(radius2)),
                  upperCosine=float(np.sqrt(radius2)),active=np.flatnonzero(active).tolist())
    return x,record
