"""Apply camera-constrained range continuation in the standard skin basis."""
import numpy as np
from scipy import sparse
from base import triangles,catmull
from depth import continuation,fusion
from depth.rays import face_geometry,interior,digest
from . import depth_fit,registration,rig,score,strain
from .fit import safety


def channels(limits,span):
    return continuation.Channels(limits['depth']['toleranceSpan']*span,
        tuple((r,tol) for _,r,tol in score.band_spec(limits,span)))


def basis(body,v,skin,faces,views,span):
    """Use the original photographic cage prior and output subdivision.

    Choose observable controls on this input mesh only. The support rule
    is the one used for the free-cage control, 1 square mm at its scale.
    It has no effect on the source pixels counted in any evaluation.
    """
    ids,quad,_=rig.patches(body)
    base=body[ids]
    S,first=catmull(len(ids),quad)
    U,last=catmull(S.shape[0],first)
    if not np.array_equal(triangles(last),skin):
        raise ValueError('Different subdivision topology')
    B=(U@S).tocsr()
    axes=depth_fit.direction(base,quad,depth_fit.anchors(body)[ids],span)
    n,_=face_geometry(v,faces)
    counts=np.zeros(len(ids))
    for o in views:
        h,_,_=o.render(v,faces)
        hit=h[interior(h>=0)]
        support=np.bincount(hit,weights=(n[hit]@o.camera.R[2])**2,minlength=len(faces))
        lump=np.bincount(faces.ravel(),weights=support.repeat(3)/3,minlength=len(v))
        counts+=o.weight*(B.T@lump)/o.camera.scale**2
    pick=np.flatnonzero((counts>=(span/62.5)**2)&(np.linalg.norm(axes,axis=1)>0.))
    if not len(pick):
        raise ValueError('No observable, unlocked control')
    modes=fusion.basis(axes[pick],B[:,pick])
    rule=depth_fit.Recipe()
    tri=triangles(quad)
    G,mass=strain.operator(base,tri)
    _,area=face_geometry(base,tri)
    L=G.T@sparse.diags(area.repeat(2))@G
    K=(span*rule.stiffness)**2*L+sparse.diags(rule.screen*mass)
    K+=(span*rule.bending)**4*L.T@sparse.diags(1./mass)@L
    prior=sum(sparse.diags(a)@K@sparse.diags(a) for a in axes.T)
    return modes,prior[pick][:,pick],pick


def fit(body,v,skin,faces,views,span,limits,*,occluder=None,primary=None,joint_descent=False):
    """Avoid folded or intersecting trials even before the separate export checks."""
    views=tuple(views)
    if primary is None:
        primary=tuple(o.name for o in views if o.name in (*registration.MAIN,'atlasFront'))
    modes,prior,pick=basis(body,v,skin,faces,[o for o in views if o.name in primary],span)
    checks=[]
    def valid(before,trial):
        result=safety(v,trial,skin)
        checks.append(result)
        return bool(result['ok'])
    values,steps=continuation.solve(v,faces,views,modes,prior=prior,channels=channels(limits,span),
        protected=primary,occluder=occluder,check=valid,joint_descent=joint_descent)
    return values,dict(controls=len(pick),basis=digest(pick),initial=digest(v),
                       output=digest(values),primary=list(primary),safety=checks,steps=steps)
