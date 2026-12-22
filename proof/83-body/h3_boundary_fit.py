"""Use the head FEM with protected vertices held fixed during the solve."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from h3_closure import surface,normal_fit
from sculpt.surface import unit


def displacement(mat,rhs,mass,free,ratio):
    """Dirichlet boundary, plus a short bending scale in the proposed displacement.

    Keep full rows for the Laplacian including the boundary so the
    derivative also tapers where a neighbouring triangle cannot move.
    """
    if (free.dtype!=bool or not free.any() or free.shape!=mass.shape or
            not np.isfinite(ratio) or ratio<0 or (mass<=0).any()):
        raise ValueError("Check movable set and element mass")
    sub=mat.astype(float)[:,free]
    system=sub[free,:]
    if ratio:
        lap=sub-sparse.diags(mass,format="csr")[:,free]
        system=system+lap.T@sparse.diags(ratio**2/mass,format="csr")@lap
    out=np.zeros(len(free))
    out[free]=spsolve(system.tocsc(),rhs[free])
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite surface step")
    return out


def solve(v,t,weight,normal,confidence,*,length=.012,bend=.003,steps=2):
    if not .001<=length<=.05 or not 1<=steps<=6:
        raise ValueError("Check integration scale")
    out=v.copy()
    kernel=surface.average(t,len(v))
    free=weight>.03
    for _ in range(steps):
        guide=surface.normals(out,t)
        for _ in range(6):
            guide=kernel@guide
        guide=unit(guide)
        compatible=np.clip((np.sum(guide*normal,axis=1)-.05)/.60,0.,1.)
        w=weight*confidence*compatible*np.clip(guide[:,2]*2.,0.,1.)
        target=unit(guide+(normal-guide)*w[:,None])
        mat,rhs,mass=normal_fit.elements(out.astype('f'),t,guide.astype('f'),target.astype('f'),length)
        dz=displacement(mat,rhs,mass,free,bend/length)
        step=guide*(.006*np.tanh(dz/.006))[:,None]
        out=normal_fit.guarded_update(out,t,step)
    if not np.array_equal(v[~free],out[~free]):
        raise ValueError("Moved the fixed boundary")
    return out,dict(free=int(free.sum()),mm=np.percentile(np.linalg.norm(out[free]-v[free],axis=1)*1e3,[50,95,100]).tolist())
