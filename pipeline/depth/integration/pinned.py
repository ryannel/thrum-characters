"""Short-range fitting on irregular projected triangles with fixed boundary vertices."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg


def boundary(faces, count):
    """Vertices incident on an open edge, including both banks of an occlusion."""
    if (faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "ui" or
            not len(faces) or faces.min()<0 or faces.max()>=count):
        raise ValueError("Check surface indices")
    a,b = np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]).astype(np.int64).T
    code,n = np.unique(np.minimum(a,b)*count+np.maximum(a,b),return_counts=True)
    if np.any(a==b) or np.any(n>2):
        raise ValueError("Degenerate or nonmanifold boundary")
    edges = code[n==1]
    return np.unique(np.r_[edges%count,edges//count])


def area_weighted(faces, areas, count):
    """Lump projected area at vertices so splitting a triangle adds no evidence."""
    if (areas.shape!=(len(faces),) or not np.isfinite(areas).all() or np.any(areas<=0)
            or faces.shape!=(len(areas),3) or faces.dtype.kind not in "ui" or
            not len(faces) or faces.min()<0 or faces.max()>=count):
        raise ValueError("Check observed triangle areas")
    return np.bincount(faces.ravel(),np.repeat(areas/3.,3),minlength=count)


def solve(job, free, *, passes=3):
    """Take Gauss-Newton steps only on free coordinates of a projective fit.

    Each block has a positive depth term. Use conjugate gradients with a
    diagonal preconditioner to keep memory bounded after local subdivision.
    Check the residual and cost after every step. Never move a fixed height.
    """
    if (not isinstance(passes,int) or passes<1 or free.dtype!=bool or
            free.shape!=job.start.shape or not free.any()):
        raise ValueError("Expected free coordinates on the current chart")
    w = job.start.copy()
    trace = []
    for _ in range(passes):
        cost,rhs,system = job.evaluate(w,True)
        if not trace:
            trace.append(cost)
        if np.max(np.abs(rhs[free]))<1.e-10:
            break
        a = system[free][:,free]
        del system
        b = rhs[free]
        diagonal = a.diagonal()
        if not np.all(np.isfinite(diagonal)&(diagonal>0)):
            raise ValueError("Unconstrained vertex")
        step,status = cg(a,b,M=sparse.diags(1./diagonal),rtol=1.e-9,atol=0.,maxiter=1200)
        if (status or not np.isfinite(step).all() or
                np.linalg.norm(a@step-b)>1.e-8*np.linalg.norm(b)):
            raise ValueError("Unresolved plane correction")
        trial = w.copy()
        for power in range(12):
            trial[free] = w[free]-step*.5**power
            after = job.evaluate(trial,False)
            if after<cost:
                break
        else:
            break
        w = trial
        trace.append(after)
        if cost-after<1.e-7*cost:
            break
    return w/(job.camera.scale+job.camera.inverse_distance*w),trace
