"""Fit one smooth normal displacement to fixed silhouettes and observed ranges."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
import cv2
from base import unit
from raster import sample
from ..section import raster_camera
from ..registration import distance
from .surface import normals, average, redistribute, relax
from .normal_fit import at_scale, scalar, guarded_update


def constraints(e, pitch):
    cam=e.camera
    scale=min(1.,1./(pitch*cam.scale))
    dims=np.maximum(3,np.rint(np.array(e.z.shape[::-1])*scale)).astype(int)
    # Pixel centres of the same original calibration at the working resolution.
    c=cam.resample(scale)
    y,x=np.mgrid[0:dims[1],0:dims[0]]
    mask=cv2.remap(np.uint8(e.domain),np.float32((x+.5)/scale-.5),
                   np.float32((y+.5)/scale-.5),cv2.INTER_NEAREST)>0
    sdf=distance(mask)
    depth,n,valid,_,ratio=at_scale(e,pitch)
    return c,mask,sdf,depth,n,valid,ratio


def votes(v,t,guide,ref,exposure,span):
    c,mask,target,z,n,valid,ratio=ref
    w,h=mask.shape[::-1]
    pos=c.project(v).astype("f")
    uv=pos[:,:2]
    hit,_,d=raster_camera(c,pos,t,w,h)
    inside=hit>=0
    contour=distance(inside)
    in_frame=(uv[:,0]>0)&(uv[:,0]<w-1)&(uv[:,1]>0)&(uv[:,1]<h-1)
    projected=(v@np.float32(c.R.T))
    view=np.float32(c.R[2])
    k=getattr(c,"inverse_distance",0.)
    if k:
        origin=np.float32(c.origin)+view/k
        direction=unit(origin-v)
        cos=scalar(direction,guide)
        den=1.-k*(pos[:,2]-c.offset[2])
    else:
        cos=guide@view
        den=np.ones(len(v),"f")
    gap=sample(d,uv,cv2.INTER_NEAREST)-pos[:,2]
    vis=gap<2.5/c.scale
    delta=sample(target,uv)*den/c.scale
    rim=sample(contour,uv)
    measured=sample(z,uv)
    support=sample(valid,uv)
    incidence=np.clip(cos,0.,1.)
    # An inward or outward range difference is projected onto the vertex ray.
    motion=(measured-pos[:,2])*incidence
    face=(np.clip(incidence*1.35,0.,1.)**4 * support * vis * in_frame *
          np.clip(sample(n,uv)[:,2]*1.3,0.,1.))
    face/=1.+(motion/(.14*span))**2
    # Admit only genuine outer contours. Ignore internal occlusions, e.g.
    # an arm seen against the torso or the front of a projecting feature.
    depth_near=cv2.dilate(d,np.ones((3,3),np.uint8))
    close=(sample(depth_near,uv,cv2.INTER_NEAREST)-pos[:,2]) < .19*span
    rim_weight=np.exp(-np.square(np.maximum(0,rim-1.)/1.6))
    silhouette=in_frame*close*rim_weight*np.exp(-np.square(cos/.36))
    silhouette/=np.sqrt(1.+(delta/(.14*span))**2)
    if not exposure.silhouette:
        silhouette*=.25
    if exposure.ordering is not None:
        from .contour_layers import distinguish
        delta,silhouette=distinguish(v,guide,c,exposure.ordering.at(c,mask,span),
                                    span,delta,silhouette)
    return motion,face,delta,silhouette


def fit_outline(v,t,exposures,span,spacing,*,passes=4,authority=2.,rim=9.,smooth=.086,
                bound=.06,damping=.62,debug=False):
    """Match broad width at every view before committing high frequencies."""
    data=[constraints(e,spacing*.46) for e in exposures]
    kernel=average(t,len(v))
    deg=np.diff(kernel.indptr).astype("f")
    graph=kernel.copy()
    graph.data.fill(1.)
    lam=.25*(smooth*span/spacing)**2
    lap=lam*(sparse.diags(deg,format="csr")-graph)
    for step in range(passes):
        guide=normals(v,t)
        for _ in range(10):guide=kernel@guide
        guide=unit(guide)
        mass=np.full(len(v),.12,"f")
        rhs=np.zeros_like(mass)
        if debug:line=[]
        for i,(ref,e) in enumerate(zip(data,exposures)):
            dz,zw,ds,sw=votes(v,t,guide,ref,e,span)
            priority=authority if i==0 else 1.
            gain=priority*e.gain
            sw*=rim
            mass+=gain*(zw+sw)
            rhs+=gain*(zw*dz+sw*ds)
            if debug:
                line.append(round(float(np.sum(np.abs(ds)*sw)/(sw.sum()+1.e-7)),2))
        mat=lap+sparse.diags(mass,format="csr")
        x,code=cg(mat,rhs,rtol=.0002,maxiter=180,M=sparse.diags(1./mat.diagonal(),format="csr"))
        if code<0 or not np.isfinite(x).all():
            raise ValueError("Invalid contour integration")
        x=bound*span*np.tanh(x/(bound*span))
        proposal=damping*x[:,None]*guide
        # Redistribute tangentially to avoid clusters near a moving contour.
        u=(kernel@v-v)
        proposal+=.35*(u-.8*scalar(u,guide)[:,None]*guide)
        v=guarded_update(v,t,proposal)
        v=relax(v,t,pairs=1,amount=.48)
        if debug:print("Outline",step,code,line,np.percentile(x,[2,50,98]).round(2))
    return v
