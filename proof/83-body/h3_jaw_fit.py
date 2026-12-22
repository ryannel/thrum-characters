"""Identify the lower jaw on both measured scales of the covered Revised front."""
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from h3_capture_fit import SIZE, REGIONS
from h3_front_transfer import unit, sample
from h3_front_folds import anchor_faces
from h3_range_balance import repeated_depth
from depth.integration import crease, projective
from depth.rays import face_geometry


@dataclass
class Crossing:
    start: int
    end: int
    curve: np.polynomial.Polynomial
    spread: float

    def signed(self,x,y):
        return (y-self.curve(x))/np.sqrt(1.+self.curve.deriv()(x)**2)

    def distance(self,x,y):
        dx = np.maximum(0,np.maximum(self.start-x,x-self.end))
        return np.hypot(self.signed(x,y),dx)

    def record(self):
        return dict(start=self.start,end=self.end,curve=self.curve.convert().coef.tolist(),
                    fitP90=round(self.spread,5))


def at(field, u, v, *, shape=None, box=None):
    """Align the sample centres in the same orientation as the head study."""
    a,b,c,d = box or (0,0,SIZE[0],SIZE[1])
    if shape:
        u = ((u+.5)*(SIZE[0]/shape[1])-a)*(field.shape[1]/(c-a))-.5
        v = ((v+.5)*(SIZE[1]/shape[0])-b)*(field.shape[0]/(d-b))-.5
    return sample(field,u.astype("f"),v.astype("f"))


def trace(depth, local, box):
    """Require a long fall in whole-body depth and a nearby jump in the head.

    Both location and direction come from training observations. Use the tight
    point prediction only to locate the transition. Its range origin and units
    remain independent of the full-frame prediction.
    """
    if depth.ndim!=2 or local.ndim!=2 or len(box)!=4:
        raise ValueError("Check body and head range fields")
    x0,y0,x1,y1 = box
    if not (0<=x0<x1<=SIZE[0] and 0<=y0<y1<=SIZE[1]):
        raise ValueError("Invalid head crop")
    h,w = depth.shape
    def limits(a,b,r):
        return np.arange(np.ceil((a+(b-a)*r[0])-.5),np.floor((a+(b-a)*r[1])-.5),dtype=int)
    cols = limits(x0*w/SIZE[0],x1*w/SIZE[0],(.22,.78))
    rows = limits(y0*h/SIZE[1],y1*h/SIZE[1],(.52,.82))
    if min(len(cols),len(rows))<32 or rows[0]<3 or rows[-1]+3>=h:
        raise ValueError("Insufficient sampling of the head")
    yy = rows[:,None]
    fall = depth[yy-3,cols]-depth[yy+3,cols]
    labels,_ = ndimage.label(fall.max(axis=0)>.025)
    runs = [r for r, in ndimage.find_objects(labels) if r.stop-r.start>=.25*len(cols)]
    if len(runs)!=1:
        raise ValueError("No unique sustained drop below the face")
    start,end = int(cols[runs[0].start]),int(cols[runs[0].stop-1])
    v,u = np.mgrid[rows[0]:rows[-1]:.25,start:end+1:.5].astype("f")
    coarse = at(depth,u,v-3)-at(depth,u,v+3)
    path = v[coarse.argmax(axis=0),np.arange(v.shape[1])]
    raw = at(local,u,v,shape=depth.shape,box=box)
    difference = raw[6:]-raw[:-6]
    centres = v[3:-3]
    local_step = np.where(np.abs(centres-path)<5,difference,-np.inf)
    pick = centres[local_step.argmax(axis=0),np.arange(v.shape[1])]
    selected = (u[0]>start+2)&(u[0]<end-1.5)
    x,y = u[0,selected],pick[selected]
    if len(x)<32 or not np.isfinite(y).all() or (local_step[:,selected].max(axis=0)<=0).any():
        raise ValueError("Unconfirmed edge in the tight head")
    curve = np.polynomial.Polynomial.fit(x,y,5)
    p90 = np.percentile(np.abs(curve(x)-y),90)
    if p90>1. or np.percentile(np.abs(path[selected]-y),90)>4.:
        raise ValueError("Uncertain jaw position")
    return Crossing(start+2,end,curve,float(p90))


def inputs(study):
    suffix = REGIONS["head"][0]
    depth = repeated_depth(study.solver,study.trial.view)
    local,_,box = study.fields["head"]
    if study.plan["jobs"]["pointmap"+suffix]["box"]!=box:
        raise ValueError("Different head measurements")
    curve = trace(depth,study.solver.data["pointmap"+suffix][:,:,2],box)
    return depth,local,box,curve


def fit(view, mesh, marks, domain, data, *, separate=True, follow=False, length=.008, limit=.010):
    depth,local,box,curve = data
    cam = view.camera
    projected = cam.project(mesh.xyz)
    n = len(mesh.xyz)
    count = int(domain.sum())
    if not np.allclose(projected[:count,:2],np.column_stack(np.nonzero(domain)[::-1]),atol=.0002,rtol=0.):
        raise ValueError("Different stamp or vertex order")
    x,y = projected[:,:2].T
    band = (x>curve.start-24)&(x<curve.end+24)
    near = np.zeros(len(x),bool)
    near[band] = curve.distance(x[band],y[band])<14
    affected = near[mesh.faces].any(axis=1)
    ids,reverse = np.unique(mesh.faces[affected],return_inverse=True)
    faces = reverse.reshape(-1,3)
    xy = projected[ids,:2]
    signed = curve.signed(*xy.T)
    if follow and not separate:
        raise ValueError("A narrow connector requires both banks")
    if separate:
        strip = crease.subdivide(xy,faces,signed,half_distance=.008 if follow else None)
        crease.require_open_ends(strip,ids,mesh.faces)
    else:
        strip = crease.Strip(xy,faces,np.zeros(len(faces),bool),np.empty(0,dtype=int))
    uv,tri = strip.xy,strip.faces
    parent = strip.parents
    ix = np.r_[ids,ids[parent]]
    start = projected[ix,2]
    seen = np.zeros(len(ix),bool)
    seen[:len(ids)] = ids<count
    seen[seen] = view.valid[domain][ids[ids<count]]
    distance = curve.distance(*uv.T)
    confidence = np.where(seen,1.,1.e-6)+50*np.clip((distance-7)/6,0.,1.)**4
    reference,single = start.copy(),start.copy()
    i,j = np.rint(uv[seen]).astype(int).T
    reference[seen] = depth[j,i]
    single[seen] = view.z[j,i]
    centres = uv[tri].mean(axis=1)
    u,v = centres[:,0:1],centres[:,1:2]
    fine = unit(at(local,u,v,shape=depth.shape,box=box)[:,0])
    whole = at(view.normal,u,v)[:,0]
    # Original directions are zero on missing rays. Interpolation reduces
    # their vote next to that edge. It never gives evidence to the connector.
    axis = unit(.5*fine+.5*whole)
    original = single.copy()
    def taper(t):
        t = np.clip(t,0.,1.)
        return t*t*(3.-2.*t)
    if follow:
        # Retain the prior where the previous solver already reconciled
        # the two fields. Transition in directions, not just positions.
        pin = np.clip((distance-11)/2,0.,1.)**4
        confidence = np.where(seen,1.,1.e-6)+50*pin
        prior = taper((distance-.5)/3)
        reference = reference*(1.-prior)+start*prior
        single = single*(1.-prior)+start*prior
        weight = taper((distance-4)/8)[tri].mean(axis=1)[:,None]
        before = face_geometry(cam.unproject(np.column_stack((uv,start))),tri)[0]
        axis = unit(axis*(1.-weight)+before*weight)
    base = projective.objective(uv,tri,cam,start,reference,single,confidence,axis,
                                length=length,knee=.005,gain=10. if follow else 40.)
    job = crease.Limited(**vars(base),observed=seen,limit=limit,original=original*cam.scale)
    job.area[strip.connector] = 0.
    job.start = crease.tangent_seed(job,uv)
    job.motion = .04*np.clip(axis[:,2]+.16,.13,1.)**2
    if follow:
        job.screen *= 1.+10.*taper((distance-5)/6)
        job.area *= 1.+120.*taper((distance[tri].mean(axis=1)-4)/7)
    z,costs = job.solve(12)
    z = start+np.clip((14-distance)/3,0.,1.)*(z-start)
    # Only update the local chart. New vertices get zero support even on
    # the contour. Keep original first-hit coordinates on the stamp.
    vertices = np.vstack((mesh.xyz,np.zeros((len(parent),3))))
    update = np.r_[ids,np.arange(n,n+len(parent))]
    vertices[update] = cam.unproject(np.column_stack((uv,z)))
    vertices = vertices.astype("f").astype(float)
    if not np.array_equal(vertices[:n][~near],mesh.xyz[~near]):
        raise ValueError("Changed the fixed exterior of the jaw")
    report = dict(curve=curve.record(),length=length,limit=limit,costs=costs,
                  supported=int(seen.sum()),new=len(parent),strip=int(strip.connector.sum()))
    if separate:
        gaps = strip.order(vertices[update,2])
        report["gapMm"] = np.percentile(gaps*1.e3,[0,50,100]).round(5).tolist()
        after = np.vstack([mesh.faces[~affected],update[tri]]).astype(mesh.faces.dtype)
        after = anchor_faces(after,count,n)
    else:
        after = mesh.faces
    result = replace(mesh,xyz=vertices,faces=after,prior=np.pad(mesh.prior,(0,len(parent))))
    target = np.zeros_like(view.z)
    target[domain] = vertices[:count,2]
    return result,np.pad(marks,(0,len(parent))),target,report
