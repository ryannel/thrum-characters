"""Report and fit the pixel offset of structure, independent of anatomy.

Pixel matches propose one 3D motion of the existing surface. A ray never
deposits a second copy, and calibration, source masks and scores remain
fixed. Tangential evidence comes from gradients in the normal image.
"""
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from base import unit, ramp
from raster import sample
from .deform import metrics
from .match import features, gradients, dot, blur, raster_normals
from .outline import constraints, votes
from .surface import normals, average


def match_field(v,t,n,camera,domain,normal,support,span,**options):
    actual,seen,z=raster_normals(camera,domain.shape[::-1],v,t,n)
    mask=domain & (support>.5) & (normal[:,:,2]>0.)
    flow,confidence,check=features(actual,seen,normal,mask,camera.scale*span,**options)
    # A smooth patch may constrain depth, while saying very little about
    # position along the image. Keep the two measurements independent.
    dx,dy=gradients(actual)
    signal=blur(dot(dx,dx)+dot(dy,dy),1.8)
    structure=signal/(signal+.0025)
    confidence*=structure
    return flow,confidence,z,check


def proposals(points,faces,n,images,span,*,pitch,structure=1.,contour=1.,depth=.1,options=None):
    """Project the shift onto each camera's two observable image axes.

    Accumulate normal equations per vertex. A single frontal pixel offset
    cannot constrain projection along the frontal sight line. An oblique or
    profile can. Use separate, robust normal-plane votes from range.
    """
    lhs=np.zeros((len(points),3,3))
    rhs=np.zeros_like(points,dtype=float)
    diagnostics={}
    g=average(faces,len(points))
    guide=unit(g@(g@n))
    def add(axes,displacement,confidence):
        for a,b,w in zip(axes,displacement,confidence,strict=True):
            f=a*w[:,None]
            rhs[:]+=f*b[:,None]
            lhs[:]+=a[:,:,None]*f[:,None,:]
    for e in images:
        ref=constraints(e,pitch)
        c,m,sdf,z,target,valid,ratio=ref
        if getattr(c,'inverse_distance',0.):
            raise ValueError('Projected offsets need an orthographic calibration')
        flow,trust,buffer,info=match_field(points,faces,n,c,m,target,valid,span,**(options or {}))
        pos=c.project(points).astype('f')
        xy=pos[:,:2]
        uv=sample(flow,xy)
        ray=c.R[2]
        inc=guide@ray
        # Test in a real z-buffer at the original point before considering
        # where it could move. Reject occluded, cropped and rear-facing votes.
        dist=sample(buffer,xy,cv2.INTER_NEAREST)-pos[:,2]
        ok=(np.abs(dist)<2.5*pitch) & (inc>0) & (xy[:,0]>0) & (xy[:,0]<m.shape[1]-1)
        ok&=(xy[:,1]>0)&(xy[:,1]<m.shape[0]-1)
        w=sample(trust,xy)*ok*ramp(.03,.6,inc)*ramp(-.04,.24,n@ray)
        d=uv*np.float32([1.,-1.])/c.scale
        w*=structure*e.gain/(1.+np.square(np.linalg.norm(d,axis=1)/(.125*span)))
        # Perpendicular projection preserves the null direction.
        lhs+=w[:,None,None]*(np.eye(3)-np.outer(ray,ray))
        rhs+=w[:,None]*(d@c.R[:2])
        dz,zw,ds,sw=votes(points,faces,guide,ref,e,span)
        out=unit(guide-inc[:,None]*ray)
        bound=.082*span
        add([guide,out],[bound*np.tanh(dz/bound),bound*np.tanh(ds/bound)],
            [e.gain*depth*zw,e.gain*contour*sw])
        info['voters']=int((w>0).sum())
        info['projectedMm']=float(np.sum(w*np.linalg.norm(d,axis=1))/(w.sum()+1.e-9))
        diagnostics[e.name]=info
    return lhs,rhs,diagnostics


def elastic(v,t,lhs,rhs,span,freedom,*,radius=.067,ridge=.06,iterations=3):
    """Solve the coupled 3D system using a shared scalar Helmholtz factorisation.

    Split the per-vertex tensors by a spectral upper bound. Each iteration
    majorises the anisotropic data term and exactly minimises its isotropic
    surrogate with the same membrane. No sensor is allowed to create
    separate topology to get a better local score.
    """
    from scipy.sparse.linalg import splu
    mass,lap=metrics(v,t)
    w=np.linalg.eigvalsh(lhs)[:,-1]
    lock=freedom<1.e-4
    k=(radius*span)**2
    strength=mass*(w+ridge+3.*(1.-freedom))
    valid=~lock
    mat=sparse.diags(strength)+k*lap
    active=mat.tocsr()[valid][:,valid].tocsc()
    correction=w[:,None,None]*np.eye(3)-lhs
    correction=np.asarray(correction,dtype=float)
    factor=splu(active)
    motion=np.zeros_like(v,dtype=float)
    for _ in range(iterations):
        force=(rhs+np.einsum('ijk,ik->ij',correction,motion))*mass[:,None]
        motion[valid]=factor.solve(force[valid])
    if not np.isfinite(motion).all():
        raise ValueError('Non-finite elastic solve')
    return motion*freedom[:,None]


def register(v,t,images,span,freedom,*,pitch=.012,radius=.063,**kw):
    n=normals(v,t)
    a,b,info=proposals(v,t,n,images,span,pitch=pitch*span,**kw)
    move=elastic(v,t,a,b,span,freedom,radius=radius)
    return move,info
