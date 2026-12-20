"""Fit one continuous control mesh to registered range images.

The caller supplies subdivision stencils and constraints. The projection,
visibility, screen-space contour and surface terms know nothing about a
particular rig, region, sensor name or unit of length.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from base import unit
from .surface import normals, average
from .normal_fit import scalar, collect, elements
from .outline import constraints, votes


def metrics(v,t):
    """Lumped mass and triangle stiffness, including open patch boundaries."""
    a,b,c=v[t.T]
    area=np.maximum(np.linalg.norm(np.cross(b-a,c-a),axis=1)*.5,1.e-14)
    mass=np.bincount(t.ravel(),np.repeat(area/3,3),minlength=len(v))
    i,j=t.ravel(),np.roll(t,-1,1).ravel()
    length2=np.sum((v[i]-v[j])**2,axis=1)
    w=np.repeat(area*2/3,3)/np.maximum(length2,1.e-14)
    h=sparse.csr_matrix((w,(i,j)),shape=(len(v),len(v)))
    h=h+h.T
    return mass,sparse.diags(np.asarray(h.sum(1)).ravel())-h


def field_vectors(v,t,images,prepared,span,*,rim=8.,depth=1.,smoothing=2):
    """Mean independent range and width votes per vertex, with robust influence.

    Use normal-plane residuals for range and move along each silhouette's
    screen-space outward ray for width. A tangent measurement at a true
    silhouette remains well conditioned when depth is almost unavailable.
    """
    g=average(t,len(v))
    guide=normals(v,t)
    for _ in range(smoothing):
        guide=g@guide
    guide=unit(guide)
    weight=np.zeros(len(v))
    rhs=np.zeros_like(v,dtype=float)
    summary={}
    for e,ref in zip(images,prepared,strict=True):
        dz,zw,ds,sw=votes(v,t,guide,ref,e,span)
        # Discard range votes on the empty side of a cropped sensor.
        zw*=e.gain*depth
        sw*=e.gain*rim
        axis=e.camera.R[2]
        contour=unit(guide-(guide@axis)[:,None]*axis)
        zoom=span*.12
        z=zoom*np.tanh(dz/zoom)
        s=zoom*np.tanh(ds/zoom)
        rhs+=guide*(zw*z)[:,None]+contour*(sw*s)[:,None]
        weight+=zw+sw
        summary[e.name]=dict(range=float(np.sum(np.abs(dz)*zw)/(zw.sum()+1.e-8)),
                             contour=float(np.sum(np.abs(ds)*sw)/(sw.sum()+1.e-8)))
    return rhs,weight,summary


def fit_controls(body,project,faces,images,span,control,freedom,anchor,
                 *,levels=((.48,3),(.28,3),(.16,2)),rim=12.,debug=False):
    """Apply a smooth 3D warp to both the visible surface and buried supports.

    A pair of vertices facing away from each other across a narrow valley
    still share warp coefficients. The anchor penalty acts only on the two
    axes observed by the leading camera.
    """
    if not images or np.any(freedom<0) or not np.isfinite(body).all():
        raise ValueError("Invalid control domain")
    origin=np.float64(body)
    current=origin.copy()
    primary=images[0].camera.R
    log=[]
    for h,count in levels:
        length=h*span
        working=max(span*.003,min(length*.034,span*.009))
        data=[constraints(e,working) for e in images]
        basis,prior=control(current,length)
        B=project@basis
        sites=np.flatnonzero(anchor>0)
        fixed=basis[sites,:]
        W=sparse.diags(anchor[sites])
        pins=fixed.T@W@fixed
        offset=np.zeros((basis.shape[1],3))
        start=current.copy()
        for iteration in range(count):
            v=project@current
            mass,_=metrics(v,faces)
            f,w,errors=field_vectors(v,faces,images,data,span,rim=rim)
            factor=mass*freedom/(length*length)
            target=B.T@((f@primary.T)*factor[:,None])
            system=B.T@sparse.diags(w*factor)@B
            # Incremental minimisation around the start of this scale.
            penalty=.27*prior
            mat=system+penalty
            rhs=target-penalty@offset
            fixed_error=(origin[sites]-current[sites])@primary.T
            rhs[:,:2]+=fixed.T@(W@fixed_error[:,:2])
            update=np.column_stack([spsolve((mat+pins).tocsc(),rhs[:,:2]),
                                    spsolve(mat.tocsc(),rhs[:,2])])
            if not np.isfinite(update).all():
                raise ValueError("Non-finite control solution")
            norm=np.linalg.norm(update,axis=1,keepdims=True)
            update*=np.minimum(.82,.22*length/np.maximum(norm,1.e-9))
            offset+=update
            current=start+(basis@offset)@primary
            log.append(dict(pitch=length,iteration=iteration,views=errors,
                            move=float(np.linalg.norm(basis@update,axis=1).max())))
            if debug:
                print("Warp",h,iteration,round(log[-1]["move"],3),
                      np.round([e["contour"] for e in errors.values()],2),flush=True)
    return current,log


def fit_relief(source,t,images,span,freedom,*,pitch,reach,power=10.,mix=.82,
               smoothing=5,depth=.15,strength=.015):
    """Integrate observed slopes, protecting unknowns and rig attachment points."""
    v=source.astype("f")
    if len(freedom)!=len(v) or np.any(freedom<0) or np.any(freedom>1):
        raise ValueError("One confidence in [0,1] per vertex")
    m=average(t,len(v))
    actual=normals(v,t)
    guide=actual.copy()
    for _ in range(smoothing):
        guide=m@guide
    guide=unit(guide)
    measured,w,dz,owner,share=collect(v,t,images,guide,actual,pitch,span,power=power)
    trust=freedom*w/(w+.075)*np.clip(1.7*scalar(measured,guide),0.,1.)
    # Unseen surfaces retain their existing differential shape, including
    # crevices. Coupling to the surrounding patch is through the displacement.
    target=unit(actual+mix*trust[:,None]*(measured-actual))
    system,rhs,penalty=elements(v,t,guide,target,reach*span)
    extra=np.maximum(0.,(1.-freedom)*8.)+strength
    system=system+sparse.diags(penalty*extra)
    allowed=freedom>.0001
    delta=np.zeros(len(v))
    bound=.06*span
    goal=rhs+penalty*depth*trust*np.clip(dz,-bound,bound)
    delta[allowed]=spsolve(system.tocsr()[allowed][:,allowed].tocsc(),goal[allowed])
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite relief")
    motion=bound*np.tanh(delta/bound)*freedom
    info=dict(unobserved=int(np.sum(owner<0)),support=int((trust>0).sum()),
              effective=int(allowed.sum()),motion=np.percentile(motion,[0,1,50,99,100]).tolist())
    return guide*motion[:,None],info

