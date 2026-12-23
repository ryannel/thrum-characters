"""Fit retained body samples at their native rays while protecting prior measurements."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from h3_body import read_view
from h3_map_sources import classify
from h3_edge_detail import read,unit
from h3_front_resolution import resize
from h3 import SIZE
from depth.rays import face_geometry
from depth.section import outward,raster_camera
from depth.integration import observations,projective,pinned,dihedral


def source(solver,camera):
    """Restore both range observations and directions before the scoring filter."""
    coarse,_,meta = read_view(solver.spec)
    view = solver.standard
    with np.load(solver.folder/"fields.npz",allow_pickle=False) as data:
        raw = data["pointmap"][...,2]
    n = coarse.normal
    category,centre = classify(view.foreground,coarse.foreground,n[...,2],raw,view.valid)
    z = (centre-raw)*meta["depthScale"]
    heights,(scale,bias) = solver.average
    mean = resize(heights,z.shape).astype(float)*scale+bias
    if not np.allclose(z[view.valid],view.z[view.valid],rtol=0.,atol=1.e-7):
        raise ValueError("Check original body positions")
    y,x = np.indices(z.shape)
    xy = np.column_stack((x.ravel(),y.ravel()))
    cam = camera.resample(.5)
    sight = observations.incidence(cam,xy,n.reshape(-1,3)).reshape(z.shape)
    return SimpleNamespace(camera=cam,z=z,mean=mean,normal=n,category=category,
                           missing=view.foreground&~view.valid,sight=sight)


def region(view,mask,mesh,marks,solver,fields):
    """Chart near native samples omitted by the original joint depth mask."""
    cam = view.camera
    sensor = source(solver,cam)
    shape = sensor.z.shape
    if view.z.shape!=tuple(2*i for i in shape):
        raise ValueError("Expected the registered two-times camera")
    chart = cam.project(mesh.xyz)
    tri = mesh.faces
    hit = raster_camera(sensor.camera,sensor.camera.project(mesh.xyz),tri,*shape[::-1])[0]
    use = sensor.missing&(hit>=0)
    y,x = np.nonzero(use)
    pos = np.column_stack((2*x+.5,2*y+.5))
    # Keep every original measured triangle fixed. Also pin all open banks.
    frame = view.render(mesh.xyz,tri)[0]
    if not np.array_equal(frame>=0,mask):
        raise ValueError("Different front support")
    locked = marks.astype(bool)
    locked[:int(mask.sum())] |= view.valid[mask]
    locked[tri[frame[mask&view.valid]]] = True
    locked[pinned.boundary(tri,len(locked))] = True
    def neighbours(seed):
        near = np.zeros(len(chart),bool)
        near[tri[seed[tri].any(axis=1)]] = True
        return near
    initial = np.zeros(len(chart),bool)
    initial[tri[hit[use]]] = True
    free = neighbours(initial)&~locked
    nearby = neighbours(free)|initial
    selected = np.flatnonzero(nearby[tri].any(axis=1))
    ids,inv = np.unique(tri[selected],return_inverse=True)
    faces = inv.reshape(-1,3)
    location = np.searchsorted(selected,hit[use])
    if not np.array_equal(ids[faces[location]],tri[hit[use]]):
        raise ValueError("Wrong sensor triangle")
    xy = chart[ids,:2]
    centres = xy[faces].mean(axis=1)
    original = face_geometry(mesh.xyz[ids],faces)[0]@cam.R.T
    normal = unit(read(sensor.normal,centres,mask.shape).astype(float))
    if (np.linalg.norm(normal,axis=1)<.999).any():
        raise ValueError("Invalid source direction")
    facing = observations.incidence(cam,centres,normal)
    px,py = ((centres+.5)*[SIZE[0]/mask.shape[1],SIZE[1]/mask.shape[0]]).T
    local = np.zeros_like(normal)
    for field,_,box in fields.values():
        a,b,c,d = box
        inside = (px>a)&(px<c)&(py>b)&(py<d)
        if inside.any():
            local[inside] = unit(read(field,centres[inside],mask.shape,box).astype(float))
    return SimpleNamespace(sensor=sensor,use=use,pixels=pos,xy=xy,z=chart[ids,2],faces=faces,indices=ids,
                           centre=centres,original=original,facing=facing,body=normal,local=local,
                           location=location,free=free[ids],camera=cam,view=view,frame=frame)


# Range influence, direction influence, retain local directions, trust the lens.
TRIALS = dict(rangeonly=(.04,0.,False,False),direction=(0.,1.,False,False),
              bothfields=(.04,1.,False,False),localfields=(.01,1.,True,True),
              softfields=(.003,.45,True,True))


# Second test. Do not mix a slope vote into a plane that was never hit.
SEPARATE = dict(nativedirections=(1.,0.),overlap=(0.,.04),decoupled=(1.,.04),
                gentle=(.25,.004))


def independent(p,name):
    turn,gain=SEPARATE[name]
    xy,tri,cam,z=p.xy,p.faces,p.camera,p.z
    _,areas=projective.coefficients(xy,tri,cam)
    prior=pinned.area_weighted(tri,areas,len(xy))
    planes=projective.objective(xy,tri,cam,z,z,z,prior,p.original,length=.004,gain=0.)
    planes.motion *= .04
    job=dihedral.preserve(planes,3.,floor=.75)
    a,b=p.sensor.z[p.use],p.sensor.mean[p.use]
    vertices=tri[p.location]
    bary=observations.barycentric(xy[vertices],p.pixels)
    if turn:
        sample,face,share=observations.touching(tri,p.location,bary)
        n=p.sensor.normal[p.use][sample]
        # An exactly tangent observation is still useful. A back-facing
        # reading cannot supply a normal on the front of a height field.
        camera_facing=p.sensor.sight[p.use][sample]>0.
        weight=turn*share*camera_facing
        job=observations.directions(job,xy,tri[face],n,weight)
    if gain:
        # Keep incompatible readings in the report. Only ask for a joint
        # position on a ray where the two original 1 mm intervals overlap.
        active=abs(a-b)<=.002
        for position in (a,b):
            job=observations.observe(job,xy,vertices,p.pixels,position,gain*active)
    return pinned.solve(job,p.free,passes=6)


def interpolated(p,name):
    gain,turn,local,robust = TRIALS[name]
    if robust:
        # A grazing view remains useful for angle and quite noisy in depth.
        # Avoid dividing by its cosine. Never erase a reading.
        position = .05+.95*np.clip(p.sensor.sight[p.use]/.3,0.,1.)**2
        agreement = np.hypot(1.,(p.sensor.z[p.use]-p.sensor.mean[p.use])/.002)
        influence = position/agreement
        confident = .1+.9*np.clip(p.facing/.2,0.,1.)
    else:
        influence = np.ones(len(p.pixels))
        confident = np.ones(len(p.faces))
    body = p.body
    if local:
        weight = np.minimum(1.,np.linalg.norm(p.local,axis=1))*.75
        body = unit(weight[:,None]*p.local+(1.-weight[:,None])*body)
    blend = turn*confident
    target = unit((1.-blend[:,None])*p.original+blend[:,None]*body)
    xy,tri,cam,z = p.xy,p.faces,p.camera,p.z
    _,areas = projective.coefficients(xy,tri,cam)
    prior = pinned.area_weighted(tri,areas,len(xy))
    planes = projective.objective(xy,tri,cam,z,z,z,prior,target,length=.004,gain=0.)
    planes.motion *= .04
    job = dihedral.preserve(planes,3.,floor=.75)
    if gain:
        # Compare each raw observation at its own screen centre. In particular,
        # no sample comes from resizing a background-adjacent depth into the body.
        for heights in (p.sensor.z,p.sensor.mean):
            job = observations.observe(job,xy,tri[p.location],p.pixels,heights[p.use],
                                       gain*influence,width=.001)
    return pinned.solve(job,p.free,passes=6)


def solve(mesh,marks,p,name):
    result,costs = independent(p,name) if name in SEPARATE else interpolated(p,name)
    xy,cam=p.xy,p.camera
    xyz = mesh.xyz.copy()
    idx = p.indices[p.free]
    xyz[idx] = cam.unproject(np.column_stack((xy[p.free],result[p.free]))).astype("f")
    # Adjacent edges tie at sampled corners. Returning to float32 can change
    # the winner even when the original triangle stayed fixed.
    checked = p.view.valid&(p.frame>=0)
    for _ in range(8):
        hit = p.view.render(xyz,mesh.faces)[0]
        if not np.array_equal(hit>=0,p.frame>=0):
            raise ValueError("Changed the front support")
        changed = checked & (hit!=p.frame)
        if not changed.any():
            break
        fix = np.unique(mesh.faces[hit[changed]])
        xyz[fix] = mesh.xyz[fix]
    else:
        raise ValueError("Could not preserve sampled corner ownership")
    if marks[idx].any() or not outward(cam.project(xyz),mesh.faces).all():
        raise ValueError("Changed a measured position or reversed a triangle")
    diff = abs(xyz[idx,2]-mesh.xyz[idx,2])*1000.
    note = dict(edited=int(np.sum(diff>0)),movementMm=np.percentile(diff,[50,95,100]).round(6).tolist(),
                costs=np.round(costs,9).tolist())
    return replace(mesh,xyz=xyz),note
