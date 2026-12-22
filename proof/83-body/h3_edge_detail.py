"""Keep the registered outer and finger edges fixed during local plane fitting."""
from dataclasses import replace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from h3 import SIZE
from h3_front_folds import anchor_faces
from h3_front_margin import grid_owners
from h3_jaw_fit import at
from h3_refine import split
from depth.integration import pinned, projective, turns
from depth.rays import face_geometry
from sculpt.surface import unit


def interior(camera, original, fitted, reach=15.):
    """Reuse the exact bank vertices and diagonals of the earlier hollow."""
    ring = pinned.boundary(original.faces,len(original.xyz))
    if (fitted.xyz.shape!=original.xyz.shape or not len(ring) or
            not np.array_equal(ring,pinned.boundary(fitted.faces,len(fitted.xyz))) or
            not np.isfinite(reach) or reach<=0):
        raise ValueError("Check correspondence between surfaces")
    xy = camera.project(original.xyz)[:,:2]
    change = np.abs(camera.project(fitted.xyz)[:,:2]-xy)
    if change.max()>.001:
        raise ValueError("Different camera rays")
    distance = cKDTree(xy[ring]).query(xy)[0]
    weight = turns.ramp(distance,0.,reach)
    positions = original.xyz+weight[:,None]*(fitted.xyz-original.xyz)
    positions = positions.astype("f").astype(float)
    if not np.array_equal(original.xyz[ring],positions[ring]):
        raise ValueError("Changed boundary position")
    return replace(original,xyz=positions),ring


def read(field, points, shape, box=None):
    """Keep each OpenCV query below its signed 16-bit dimension limit."""
    def sample(q):
        return at(field,q[:,0:1],q[:,1:2],shape=shape,box=box)[:,0]
    return np.concatenate([sample(q) for q in np.array_split(points,len(points)//20000+1)])


def bending(normals):
    """Second differences detect local changes in the rate of turning.

    A broad constant slope has no demand for additional triangles. A
    neighbouring high curvature sample can request the same split so both
    sides of the feature have enough vertices. Never modify the normals.
    """
    if normals.ndim!=3 or normals.shape[2]!=3 or min(normals.shape[:2])<5:
        raise ValueError("Expected a dense direction field")
    change = np.zeros(normals.shape[:2],dtype="f")
    for axis in (0,1):
        a,b = np.swapaxes(normals,0,axis),np.swapaxes(change,0,axis)
        v = np.linalg.norm(a[:-4]+a[4:]-2.*a[2:-2],axis=2)
        b[2:-2] = np.maximum(b[2:-2],np.degrees(v))
    return ndimage.maximum_filter(change,5,mode="constant")


def region(name, box, shape, points, nearest):
    a,b,c,d = box
    x = (points[:,0]+.5)*(SIZE[0]/shape[1])
    y = (points[:,1]+.5)*(SIZE[1]/shape[0])
    margin = np.minimum.reduce([x-a,c-x,y-b,d-y])*(shape[1]/SIZE[0])
    weight = turns.ramp(nearest,1.,4.)*turns.ramp(margin,3.,25.)
    if name=="head":
        # Keep the neck and its already fitted connector outside the patch.
        weight *= turns.ramp(.645-(y-b)/(d-b),0.,.04)
    return weight


def refine(study, start, support, ring, *, subdivide, evidence=None, transfer=None):
    """Fit true face normals to registered observations inside five parts.

    Keep the contact split, working camera, one open sheet, all original
    sample indices and evidence. Added points never gain observed support.
    """
    view = study.trial.view
    shape,cam = view.z.shape,view.camera
    boxes = {k:v[2] for k,v in study.fields.items()}
    _,owners = grid_owners(study.contact,boxes)
    boundary = cKDTree(cam.project(start.xyz[ring])[:,:2])
    def coordinates(positions):
        xy = cam.project(positions)[:,:2]
        distance = boundary.query(xy)[0]
        x,y = np.rint(xy).astype(int).T
        return xy,distance,owners[y,x]
    def weight(name,box,points,d):
        w = region(name,box,shape,points,d)
        if evidence is not None:
            confidence = evidence(name,box,points)
            if (confidence.shape!=w.shape or not np.isfinite(confidence).all() or
                    (confidence<0).any() or (confidence>1).any()):
                raise ValueError("Check local direction confidence")
            w *= confidence
        return w

    xy,distance,owner = coordinates(start.xyz)
    active = np.zeros(len(xy),bool)
    for i,(name,box) in enumerate(boxes.items(),start=1):
        visible = np.flatnonzero((owner==i)&(distance>2))
        points = xy[visible]
        w = weight(name,box,points,distance[visible])
        measure = read(bending(study.fields[name][0]),points,shape,box)
        active[visible] = (w>.3)&(measure>1.1)

    n = len(xy)
    xyz,faces = start.xyz.copy(),start.faces
    if subdivide and active.any():
        xyz,faces = split(xyz,faces,active)
        faces = anchor_faces(faces,int(study.contact.sum()),n)
        xy,distance,owner = coordinates(xyz)
    note = {}
    changed = np.zeros(len(xyz),bool)
    for i,(name,box) in enumerate(boxes.items(),start=1):
        enabled = (owner==i)&(distance>1.)
        indices = np.flatnonzero(enabled)
        mix = np.zeros(len(xyz))
        mix[indices] = weight(name,box,xy[indices],distance[indices])
        hit = (mix[faces]>0).any(axis=1)
        if not hit.any():
            continue
        ids,reverse = np.unique(faces[hit],return_inverse=True)
        tri = reverse.reshape(-1,3)
        p,w = xy[ids],mix[ids]
        free = w>0
        if changed[ids[free]].any():
            raise ValueError("Two patches claim the same vertex")
        old = xyz[ids]
        centres = p[tri].mean(axis=1)
        tight = unit(read(study.fields[name][0],centres,shape,box))
        frame = unit(read(study.solver.data["normal1536"],centres,shape))
        coarse = unit(read(view.normal,centres,shape))
        if name.startswith("hand"):
            target = tight
        elif name=="head":
            target = unit(.8*tight+.2*frame)
        else:
            target = unit(.6*tight+.15*frame+.25*coarse)
        ok = np.linalg.norm(target,axis=1)>.75
        previous = face_geometry(old,tri)[0]
        target[~ok] = previous[~ok]
        if transfer is not None:
            # Interpolate the requested directions before integration. A
            # second fade on height would introduce a derivative of its own.
            target = transfer(previous,target,w[tri].mean(axis=1))
        area = projective.coefficients(p,tri,cam)[1]
        confidence = pinned.area_weighted(tri,area,len(old))+25*(1.-w)**4
        axial = cam.project(old)[:,2]
        reach = .0016 if name.startswith("hand") else .0025
        fit = projective.objective(p,tri,cam,axial,axial,axial,confidence,target,
                                   length=reach,gain=0.)
        fit.area *= w[tri].mean(axis=1)*ok if transfer is None else ok
        heights,trace = pinned.solve(fit,free)
        gain = w if transfer is None else 1.
        delta = gain*.00075*np.tanh((heights-axial)/.00075)
        next_xyz = cam.unproject(np.column_stack([p,axial+delta]))
        xyz[ids[free]] = next_xyz[free]
        changed[ids[free]] = True
        note[name] = dict(reach=reach,costs=trace,adjusted=int(free.sum()),
            added=int(((ids>=n)&free).sum()),shiftUm=np.percentile(np.abs(delta[free])*1.e6,[50,95,100]).round(4).tolist())
    xyz = xyz.astype("f").astype(float)
    if not np.array_equal(xyz[ring],start.xyz[ring]) or not np.array_equal(pinned.boundary(faces,len(xyz)),ring):
        raise ValueError("Changed the outside or a finger boundary")
    model = replace(start,xyz=xyz,faces=faces,prior=np.pad(start.prior,(0,len(xyz)-n)))
    return model,np.pad(support,(0,len(xyz)-n)),note
