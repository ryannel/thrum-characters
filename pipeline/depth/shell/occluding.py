"""Interior visibility boundaries in a fixed, calibrated camera.

Surface normals cannot tell a ridge where to stop. A foreground border
must fall on the measured change of layer, even if the rest of the ray
contains a second, valid hit. Correct its position before fitting relief.
"""
from typing import NamedTuple
import cv2
import numpy as np
from scipy.spatial import cKDTree
from base import unit,ramp
from ..section import raster_camera
from .outline import constraints
from .envelope import interpolate,scanlines


class Contour(NamedTuple):
    xy: np.ndarray         # halfway between near and far pixels
    direction: np.ndarray  # image unit vector toward the far layer
    near: np.ndarray       # depth of the FOREGROUND vertex sample
    jump: np.ndarray
    area: np.ndarray       # approximate length in image pixels


def edges(depth, support, scale, minimum):
    """Signed z discontinuities. Do not mix the silhouette with internal edges.

    Estimate direction using a slightly wider derivative than position.
    Use a normalized filter at invalid pixels. Warp neither input.
    """
    s = np.float32(support)
    z = np.where(support,depth,0.).astype('f')
    def avg(a):
        return cv2.GaussianBlur(a,(0,0),1.45)
    smooth = avg(z)/np.maximum(.001,avg(s))
    grad = np.stack([-cv2.Sobel(smooth,cv2.CV_32F,i,1-i,scale=.125)
                     for i in (1,0)],axis=2)
    positions,axes,zs,jumps,weights = [],[],[],[],[]
    for i in (0,1):
        a,b = (np.s_[:,:-1],np.s_[:,1:]) if i==0 else (np.s_[:-1,:],np.s_[1:,:])
        step = z[a]-z[b]
        reliable = support[a]&support[b]
        val = np.where(reliable,abs(step),0.)
        local = cv2.dilate(val,np.ones((1,3) if i==0 else (3,1),'uint8'))
        ids = np.where((val>=local)&(val>minimum))
        g = grad[a][ids]+grad[b][ids]
        d = unit(g)
        coord = np.column_stack(ids[::-1]).astype('f')
        coord[:,i] += .5
        jump = val[ids]
        incidence = d[:,i]*np.sign(step[ids])
        # Axis sampling gives |n_x| and |n_y| edge elements per unit
        # of arc length, respectively. Their squared sum is one.
        w = np.maximum(0.,incidence)*ramp(.05,.4,incidence)
        w *= ramp(minimum,minimum*2.,jump)
        keep = w>.01
        positions.append(coord[keep])
        axes.append(d[keep])
        zs.append(np.maximum(z[a][ids],z[b][ids])[keep])
        jumps.append(jump[keep])
        weights.append(w[keep]/scale)
    return Contour(*(np.concatenate(x) for x in (positions,axes,zs,jumps,weights)))


def links(a,b,sigma):
    """Closest compatible foreground boundary. Never match opposing edges."""
    if len(b.xy)==0:
        return np.zeros(len(a.xy),int),np.full(len(a.xy),np.inf),np.zeros(len(a.xy))
    def descriptor(c):
        return np.column_stack([c.xy,sigma*c.direction])
    _,ids = cKDTree(descriptor(b)).query(descriptor(a))
    distance = np.linalg.norm(a.xy-b.xy[ids],axis=1)
    agree = np.einsum('ij,ij->i',a.direction,b.direction[ids])
    return ids,distance,agree


def evidence(a,b,c,span,*,reach=.15,orientation=.061,limit=.085):
    """Point to tangent-line residuals in model units, with reciprocal support."""
    sigma = c.scale*span
    ids,dist,agree = links(a,b,sigma*orientation)
    back,rev,parallel = links(b,a,sigma*orientation)
    def summary(d,cos,w):
        valid = cos>.5
        return dict(samples=len(d),lengthMm=float(w.sum()),opposed=int((~valid).sum()),
                    nearMm=np.percentile(d[valid]/c.scale,[50,90,95]).tolist() if np.any(valid) else None,
                    match=float(w[valid&(d<sigma*.035)].sum()/max(w.sum(),1.e-9)))
    report=dict(render=summary(dist,agree,a.area),source=summary(rev,parallel,b.area))
    if not len(a.xy) or not len(b.xy):
        return None,report
    cycle = np.linalg.norm(a.xy-a.xy[back[ids]],axis=1)
    weight = a.area*ramp(.28,.92,agree)*np.exp(-.5*((dist/(reach*sigma))**2+
                                                  (cycle/(reach*sigma))**2))
    weight *= np.sqrt(np.minimum(1.,b.area[ids]*c.scale*2.))
    weight *= np.minimum(a.jump,b.jump[ids])/np.maximum(a.jump,b.jump[ids])
    # Plane perpendicular to the measured edge and containing the
    # camera centre. Use actual unprojection for perspective cameras.
    n = b.direction[ids]
    p = c.unproject(np.column_stack([a.xy,a.near]))
    ref = c.unproject(np.column_stack([b.xy[ids],a.near]))
    across = n[:,0,None]*c.R[0]-n[:,1,None]*c.R[1]
    near = c.unproject(np.column_stack([b.xy[ids],a.near+span*.025]))
    ray = unit(near-ref)
    direction = unit(across-ray*np.sum(ray*across,axis=1)[:,None])
    gap = np.sum((ref-p)*direction,axis=1)
    delta = limit*span*np.tanh(gap/(span*limit))
    return (p,direction,delta,weight),report



def separation(a,b,c,span,*,reach=.15,orientation=.061,limit=.085):
    """Where the registered step is too shallow, separate both layers.

    A sensor offset cannot change the measured jump. Move either endpoint
    only if both its absolute range and the observed *difference* agree.
    """
    if not len(a.xy) or not len(b.xy):
        return []
    size=span*c.scale
    j,dist,agree=links(a,b,size*orientation)
    back,_,_=links(b,a,size*orientation)
    cycle=np.linalg.norm(a.xy-a.xy[back[j]],axis=1)
    w=(a.area*ramp(.45,.94,agree) * np.exp(-.5*((dist/(reach*size))**2+
               (cycle/(reach*size))**2)) * np.minimum(1.,b.area[j]*c.scale*1.6))
    # Do not let an arbitrarily distant second surface pull the rim.
    w*=ramp(.12,.48,np.minimum(a.jump,b.jump[j])/np.maximum(a.jump,b.jump[j]))
    error=b.jump[j]-a.jump
    p=c.unproject(np.column_stack([a.xy,a.near]))
    q=c.unproject(np.column_stack([a.xy,a.near-a.jump]))
    ray=unit(p-q)
    zs=b.near[j]-a.near
    fg=np.maximum(0.,np.sign(error)*zs)
    bg=np.maximum(0.,-np.sign(error)*(zs-error))
    change=w*ramp(.0,.06,abs(error)/span)
    cap=span*limit
    def move(z):
        return np.sign(error)*cap*np.tanh(np.abs(error)/cap*z/np.maximum(fg+bg,1.e-7))
    return [(p,ray,move(fg),change),(q,ray,-move(bg),change)]


def outline(mask,z,scale,*,radius=2.):
    """Oriented subpixel silhouette. No votes across a crop boundary.

    The centre of a pixel pair determines location. A physical footprint
    determines the normal independently of the depth of the adjacent pixel.
    """
    s=np.float32(mask)
    smooth=cv2.GaussianBlur(s,(0,0),radius)
    grad=np.stack([-cv2.Sobel(smooth,cv2.CV_32F,i,1-i,scale=.125)
                   for i in (1,0)],axis=2)
    items=[]
    for axis in (0,1):
        a,b=(np.s_[:,:-1],np.s_[:,1:]) if axis==0 else (np.s_[:-1,:],np.s_[1:,:])
        ids=np.where(mask[a]!=mask[b])
        xy=np.column_stack(ids[::-1]).astype('f')
        xy[:,axis]+=.5
        n=unit(grad[a][ids]+grad[b][ids])
        near=np.where(mask[a][ids],z[a][ids],z[b][ids])
        area=np.maximum(0.,n[:,axis]*(s[a][ids]-s[b][ids]))/scale
        items.append(Contour(xy,n,near,np.ones_like(near),area))
    return Contour(*(np.concatenate(x) for x in zip(*items)))


def match_outline(prior,ref,c,span,*,reach=.15,orientation=.061,limit=.085):
    """Symmetric silhouette forces only perpendicular to the contour.

    Sample both curves and apply both sets of constraints at the nearest
    compatible *rendered* depth. Moving along the contour is unobservable.
    """
    if not len(prior.xy) or not len(ref.xy):
        return None
    scale=c.scale*span
    forward,_,_=links(prior,ref,scale*orientation)
    back,_,_=links(ref,prior,scale*orientation)
    i=np.r_[np.arange(len(forward)),back]
    j=np.r_[forward,np.arange(len(back))]
    a,b=prior.direction[i],ref.direction[j]
    agree=np.einsum('ij,ij->i',a,b)
    delta=ref.xy[j]-prior.xy[i]
    err=np.sum(delta*delta,axis=1)
    w=.5*np.r_[prior.area,ref.area]*ramp(.25,.91,agree)
    w*=np.exp(-.5*err/(reach*scale)**2)
    n=unit(a+b)
    p=c.unproject(np.column_stack([prior.xy[i],prior.near[i]]))
    q=c.unproject(np.column_stack([ref.xy[j],prior.near[i]]))
    axis=n[:,0,None]*c.R[0]-n[:,1,None]*c.R[1]
    near=c.unproject(np.column_stack([ref.xy[j],prior.near[i]+span*.025]))
    ray=unit(near-q)
    normal=unit(axis-ray*np.sum(ray*axis,axis=1)[:,None])
    gap=np.sum((q-p)*normal,axis=1)
    return p,normal,limit*span*np.tanh(gap/(span*limit)),w


def rows_for(v,t,images,span,*,pitch=.0058,jump=.054,
        anchor=2.,poles=.28,exterior=False,envelope=0.,vertical=.46,
        cardinal=1.,oblique=1.,outline_weight=0.,blur=.021,range_weight=0.,**options):
    rows = []
    summary = {}
    for i,e in enumerate(images):
        c,mask,sdf,z,n,valid,ratio = constraints(e,pitch*span)
        hit,bc,d = raster_camera(c,np.float32(c.project(v)),t,*mask.shape[::-1],exterior_only=exterior)
        level = max(jump*span,5./c.scale)
        model = edges(d,hit>=0,c.scale,level)
        observed = edges(z,(valid>.6)&mask,c.scale,level)
        row,summary[e.name] = evidence(model,observed,c,span,**options)
        # The same correction field must respect every visible extent.
        # Solve them together. Serial projection can undo a prior correction
        # on another side of a thin object or at a crossing of constraints.
        alpha = e.gain*(anchor if i==0 else 1.)*(1. if e.silhouette else poles)
        alignment = np.max(np.abs(c.R[2]@images[0].camera.R.T))
        strength = ramp(.76,.97,alignment)
        if row is not None:
            p,direction,gap,w = row
            rows.append((p,direction,gap,w*alpha*(oblique+(1.-oblique)*strength)))
        if range_weight:
            for p,direction,gap,w in separation(model,observed,c,span,**options):
                rows.append((p,direction,gap,w*alpha*range_weight*(oblique+(1.-oblique)*strength)))
        if outline_weight:
            smoothing=max(1.,blur*span*c.scale)
            a=outline(hit>=0,d,c.scale,radius=smoothing)
            from .contour_layers import boundary_rows
            stats={}
            rim=boundary_rows(e,a,c,mask,z,span,radius=smoothing,report=stats,**options)
            if e.ordering is not None:
                summary[e.name]['layers']=stats
            if rim is not None:
                p,direction,gap,w=rim
                scale=alpha*(1.+strength*(cardinal-1.))
                rows.append((p,direction,gap,outline_weight*scale*w))
        if envelope:
            for axis in (0,1):
                p,direction,gap = scanlines(hit>=0,mask,d,c,axis)
                cost = envelope*alpha*(1.+strength*(cardinal-1.))
                bound = .083*span
                weight = cost*(vertical if axis else 1.)/(c.scale*np.sqrt(1.+(gap/bound)**2))
                rows.append((p,direction,bound*np.tanh(gap/bound),weight))
    return rows,summary


def fit(v,t,images,span,*,radius=.083,penalty=.145,**params):
    rows,summary=rows_for(v,t,images,span,**params)
    if not rows:
        return np.zeros_like(v),summary
    return interpolate(v,rows,radius*span,penalty),summary
