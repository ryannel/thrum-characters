"""Preserve local relief along camera rays on a detailed, open surface.

For each reliable run of normals integrate out from the centre of a
short horizontal or vertical section. Match the signed excursion from
the line between the two ends. This constrains a bend even if one
estimate of the larger surface has a different tilt. No extra vertices.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage, sparse

from raster import raster
from . import pinned, projective, range_shift, sampled


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-12)


def boundary_edges(faces,n):
    if (faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "ui" or
            not len(faces) or faces.min()<0 or faces.max()>=n):
        raise ValueError("Check surface indices")
    f = faces.astype(np.int64)
    a = f.ravel()
    b = np.roll(f,-1,axis=1).ravel()
    unique,counts = np.unique(np.minimum(a,b)*n+np.maximum(a,b),return_counts=True)
    if np.any(a==b) or np.any(counts>2):
        raise ValueError("Check open mesh")
    edges = unique[counts==1]
    return np.column_stack((edges//n,edges%n))


def guard(xy,edges,shape):
    """Break a trace on either side of an outline or internal cut."""
    ends = np.rint(64.*xy[edges]).astype("int32")
    outside = (ends< -128).all(axis=1)|(ends>64*(np.array(shape[::-1])+2)).all(axis=1)
    out = np.zeros(shape,np.uint8)
    cv2.polylines(out,list(ends[~outside.any(axis=1)]),False,1,2,cv2.LINE_8,shift=6)
    return out.astype(bool)


def derivatives(camera,xy,n,minimum=.15):
    """d log-height per pixel, in metres. Do not divide by a grazing angle."""
    if (xy.ndim!=2 or xy.shape[1]!=2 or n.shape!=(len(xy),3) or
            not np.isfinite(xy).all() or not np.isfinite(n).all() or not 0.<minimum<=1.):
        raise ValueError("Check direction field and grid")
    c = (xy-camera.center)*camera.inverse_distance/camera.scale
    slope = n[:,:2]*[-1.,1.]
    cosine = n[:,2]+np.einsum("ij,ij->i",c,slope)
    ok = (cosine>=minimum)&(np.linalg.norm(n,axis=1)>.75)
    d = np.zeros_like(slope)
    d[ok] = slope[ok]/(camera.scale*cosine[ok,None])
    return d,ok


def excursion(slope,k):
    """Signed chord in inverse depth, divided by (scale + k*w_centre).

    With h the camera log height, dw/dh = scale + k*w.
    This makes each measurement a linear equation in the three
    interpolated inverse depths, including the perspective term.
    """
    if (slope.ndim!=2 or slope.shape[1]<3 or slope.shape[1]%2!=1 or
            not np.isfinite(slope).all() or not 0.<=k<np.inf):
        raise ValueError("Check chord length, slopes and camera")
    half = slope.shape[1]//2
    d = .5*(slope[:,1:]+slope[:,:-1])
    left,right = -d[:,:half].sum(axis=1),d[:,half:].sum(axis=1)
    if not k:
        return -.5*(left+right)
    return -.5*(np.expm1(k*left)+np.expm1(k*right))/k


def rows(cam,faces,hit,bar,pixels,change,n):
    """Combine the barycentric interpolation at the three support points."""
    if (pixels.shape!=(len(change),3) or pixels.dtype.kind not in "ui" or
            np.any(pixels<0) or np.any(pixels>=hit.size) or not np.isfinite(change).all()):
        raise ValueError("Check chord endpoints")
    which = hit.ravel()[pixels]
    if np.any(which<0) or np.any(which>=len(faces)):
        raise ValueError("A chord leaves the surface")
    ids = faces[which]
    bc = bar.reshape(-1,2)[pixels].astype(float)
    bary = np.concatenate([1.-bc.sum(axis=2,keepdims=True),bc],axis=2)
    if not np.isfinite(bary).all() or np.any(bary<-.001):
        raise ValueError("Check screen barycentric weights")
    ends = np.full(len(change),-.5)
    bary *= np.column_stack([ends,1.-cam.inverse_distance*change,ends])[:,:,None]
    C = sparse.csr_matrix((bary.ravel(),ids.ravel(),np.arange(0,9*(len(change)+1),9)),
                          shape=(len(change),n))
    C.sum_duplicates()
    return C,change*cam.scale


def chords(cam,chart,faces,field,edges,*,spans=((2,1.),(4,.25),(6,.1))):
    """One, two and three times the short span. Never interpolate across a gap."""
    h,w = field.shape[:2]
    if (field.shape!=(h,w,3) or not np.isfinite(field).all() or min(h,w)<15 or
            not spans or not all(isinstance(r,int) and 0<2*r<min(h,w) and
                                 0.<gain<np.inf for r,gain in spans)):
        raise ValueError("Check normal map and requested profile spans")
    start = projective.coordinates(cam,chart[:,2])
    pos = chart.copy()
    pos[:,2] = start/cam.scale
    # Raw raster gives screen weights. Perspective-correct attribute weights
    # would apply the camera division twice to inverse depth.
    hit,bar,_ = raster(pos,faces,w,h)
    valid = (hit>=0)&(np.linalg.norm(field,axis=2)>.7)
    safe = (ndimage.distance_transform_edt(valid)>2.)&~guard(chart[:,:2],edges,(h,w))
    y,x = np.nonzero(safe)
    coords = np.column_stack([x,y])
    normal = unit(field.reshape(-1,3).astype(float))
    g,ok = derivatives(cam,coords,normal[y*w+x],minimum=.18)
    slope = np.zeros((h*w,2))
    good = np.zeros(h*w,bool)
    slope[y[ok]*w+x[ok]] = g[ok]
    good[y[ok]*w+x[ok]] = True
    blocks = []
    for r,factor in spans:
        inside = (x>=r)&(x<w-r)&(y>=r)&(y<h-r)
        centres = y[inside]*w+x[inside]
        for axis,step in enumerate((1,w)):
            index = centres[:,None]+step*np.arange(-r,r+1)
            index = index[good[index].all(axis=1)]
            bend = excursion(slope[index,axis],cam.inverse_distance)
            # Ignore tiny fluctuations, very large excursions and abrupt
            # changes where the normal may switch to a different surface.
            chosen = (abs(bend)*1000.>.07)&(abs(bend)*1000.<.65)
            n = normal[index]
            chosen &= (np.einsum("ijk,ijk->ij",n[:,1:],n[:,:-1])>.945).all(axis=1)
            if not chosen.any():
                continue
            C,v = rows(cam,faces,hit,bar,index[chosen][:,[0,r,-1]],bend[chosen],len(start))
            # Strongly disputed curvatures rapidly lose influence.
            miss = (C@start-v)/(.00025*cam.scale)
            weight = np.sqrt(factor/(1.+miss**4))
            blocks.append((C.multiply(weight[:,None]).tocsr(),v*weight))
    if not blocks:
        return sparse.csr_matrix((0,len(start))),np.empty(0)
    return sparse.vstack([b[0] for b in blocks]),np.concatenate([b[1] for b in blocks])


@dataclass
class ProfileFit:
    prior: object
    matrix: sparse.csr_matrix
    value: np.ndarray
    gain: float

    @property
    def camera(self):
        return self.prior.camera

    @property
    def start(self):
        return self.prior.start

    def evaluate(self,w,full):
        arg = self.prior.evaluate(w,full)
        loss = self.matrix@w-self.value
        cost = .5*self.gain*(loss@loss)
        if not full:
            return arg+cost
        return (arg[0]+cost, arg[1]+self.gain*(self.matrix.T@loss),
                arg[2]+self.gain*(self.matrix.T@self.matrix))


def local_equations(C,target,start,ids):
    """A fixed endpoint outside the patch still contributes its original height."""
    part = C[:,ids]
    return part,target-C@start+part@start[ids]


def active_region(chart,edge,C,shape):
    """Keep the original cut and a two-pixel collar on both banks."""
    h,w = shape
    used = np.zeros(len(chart),bool)
    used[C.indices] = True
    near = np.zeros(shape,bool)
    px,py = np.rint(chart[:,:2]).astype(int).T
    # Some image-border triangles include a projected endpoint just
    # outside the crop. Never wrap that endpoint into the opposite edge.
    inside = (px>=0)&(py>=0)&(px<w)&(py<h)
    near[py[used&inside],px[used&inside]] = True
    active = (px>=4)&(py>=4)&(px<w-4)&(py<h-4)
    active[active] &= ndimage.distance_transform_edt(~near)[py[active],px[active]]<=4.
    rim = np.unique(edge)
    active[rim] = False
    safe = np.ones(shape,bool)
    safe[py[rim].clip(0,h-1),px[rim].clip(0,w-1)] = False
    active[active] &= ndimage.distance_transform_edt(safe)[py[active],px[active]]>2.
    return active


def disputed(faces,planes,measured,normal,limit):
    """Pin every incident triangle at a disputed original sample.

    At an integer ray a small projection error can change which of the
    incident triangles the rasteriser returns. Use the entire fan.
    """
    if not 0.<limit<180.:
        raise ValueError("Check maximum incident angle")
    angle = np.linalg.norm(planes[:,None,:]-normal[faces],axis=2)
    bad = (angle>2.*np.sin(.5*np.deg2rad(limit)))&measured[faces]
    exposed = np.zeros(len(measured),bool)
    exposed[faces[bad]] = True
    ring = faces[exposed[faces].any(axis=1)]
    return np.unique(ring)


def adjust(cam,chart,faces,planes,field,normal,measured,first,repeat,scale,*,
           spans=((2,1.),(4,.25),(6,.1)),strength=.35,pull=.12,limit=None,
           normal_gain=1.,falloff=6.,coupling=0.):
    """Return edited indices, axial heights and evidence for the fit.

    scale is pixels per metre of the original full-body depth map.
    cam is the corresponding local camera, including the crop offset.
    normal_gain controls the original normals. falloff is the incident
    angle in degrees at which they have half their initial weight.
    coupling adds slope differences across edges. This interface never
    takes a second normal prediction.
    """
    count = len(chart)
    if (chart.shape!=(count,3) or planes.shape!=(len(faces),3) or
            normal.shape!=(count,3) or not np.isfinite(planes).all() or
            not np.isfinite(chart).all() or measured.dtype!=bool or
            any(t.shape!=(count,) for t in (first,repeat,measured)) or
            not all(np.isfinite(t[measured]).all() for t in (first,repeat,normal)) or
            not 0.<scale<np.inf or not 0.<=strength<np.inf or
            not 0.<=pull<=1. or cam.offset[2] or not 0.<falloff<90. or
            not 0.<=normal_gain<np.inf or not 0.<=coupling<np.inf):
        raise ValueError("Check local and full-frame measurements")
    edge = boundary_edges(faces,count)
    C,v = chords(cam,chart,faces,field,edge,spans=spans)
    active = active_region(chart,edge,C,field.shape[:2])
    if limit is not None:
        active[disputed(faces,planes,measured,normal,limit)] = False
    if not active.any():
        return np.empty(0,int),np.empty(0),dict(pairs=len(v),vertices=0,costs=[])
    group = active[faces].any(axis=1)
    ids,inv = np.unique(faces[group],return_inverse=True)
    tri = inv.reshape(-1,3)
    p = chart[ids]
    base = planes[group]
    core = measured[ids]
    z = p[:,2]
    # Keep each original measurement in the fit even under refinement.
    _,areas = projective.coefficients(p[:,:2],tri,cam)
    screen = pinned.area_weighted(tri,areas,len(ids))+4.*core
    ref = z.copy()
    delta,weight = range_shift.pressure((first[ids][core]-z[core])*scale,
                                        (repeat[ids][core]-z[core])*scale,range_shift.Options())
    ref[core] += pull*delta*weight/scale
    # The angle of each observed triangle is a soft constraint, weakening
    # rapidly on strongly disputed directions. Average directions only
    # between the incoming plane and its observation at this same point.
    mid = p[tri,:2].mean(axis=1)
    target = unit(np.stack([ndimage.map_coordinates(field[:,:,k],mid[:,::-1].T,
                                                      order=1,mode="nearest")
                            for k in range(3)],axis=1).astype(float))
    diff = np.linalg.norm(target-base,axis=1)
    influence = .8/(1.+(diff/np.deg2rad(26.))**4)
    desired = unit(base+(target-base)*influence[:,None])
    model = projective.objective(p[:,:2],tri,cam,z,ref,z,screen,desired,length=.002,gain=0.)
    # Protect original normals on incident planes which already agree.
    observed = np.where(core[:,None],normal[ids],0.)
    error = np.linalg.norm(base[:,None,:]-observed[tri],axis=2)
    off = np.max(error*core[tri],axis=1)
    prior = sampled.constrain(model,observed,core,gain=normal_gain,
                              weight=1./(1.+(off/np.deg2rad(falloff))**6))
    start = projective.coordinates(cam,chart[:,2])
    A,b = local_equations(C,v,start,ids)
    if coupling:
        from . import hinges
        H,target = hinges.rows(cam,p[:,:2],tri,field,base)
        A = sparse.vstack([A*np.sqrt(strength),H*np.sqrt(coupling)]).tocsr()
        b = np.r_[b*np.sqrt(strength),target*np.sqrt(coupling)]
        strength = 1.
    job = ProfileFit(prior,A,b,strength)
    free = active[ids]
    result,history = pinned.solve(job,free,passes=4)
    return ids[free],result[free],dict(pairs=len(v),vertices=int(free.sum()),costs=history)
