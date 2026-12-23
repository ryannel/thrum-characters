"""Fit broad range changes to the body while preserving measured detail."""
from dataclasses import replace

import numpy as np
from scipy import ndimage

import h3_fan_fit as body
from h3_grazing_fit import windows
from h3_range_balance import repeated_depth
from depth.rays import face_geometry
from depth.integration import broad, fan, projective

SPACING = {"shorter":4, "longer":16, "room":8, "broad":8, "shared":16, "guarded":16}


def region(study,mesh):
    v,mask = study.trial.view,study.contact
    boxes = [r[2] for r in study.fields.values()]
    chart,active = body.select(v,mesh,mask,boxes)
    # Do not let a broad displacement reach the separately fitted arm folds.
    arms = windows(mask.shape,study.photo.joints).any(axis=0)
    active[:int(mask.sum())] &= ~ndimage.maximum_filter(arms,size=9)[mask]
    if not active.any():
        raise ValueError("No body measurements clear of the detail regions")
    return chart,active


def solve(study,mesh,marks,patch,method):
    v,mask = study.trial.view,study.contact
    cam = v.camera
    chart,active = patch
    if method not in SPACING:
        raise ValueError("Unknown body displacement trial")
    mean = repeated_depth(study.solver,v)
    ids,inv = np.unique(mesh.faces[active[mesh.faces].any(axis=1)],return_inverse=True)
    tri = inv.reshape(-1,3)
    xy,z = chart[ids,:2],chart[ids,2]
    x,y = np.rint(xy).astype(int).T
    if not v.valid[y,x].all() or not np.isfinite(mean[y,x]).all():
        raise ValueError("Missing range at an incident plane")
    normal = v.normal[y,x].astype(float)
    tilt = (xy-cam.center)*cam.inverse_distance/cam.scale
    incidence = normal[:,2]-tilt[:,0]*normal[:,0]+tilt[:,1]*normal[:,1]
    confidence = .1+.9*np.clip(incidence,0.,1.)
    # The tangent terms penalise changes to the incoming planes. The fan
    # constraint separately compares each plane to its three readings.
    planes = projective.objective(xy,tri,cam,z,z,z,confidence,face_geometry(mesh.xyz[ids],tri)[0],
                                  length=.001,gain=0.,motion=.252)
    strength = planes.screen.copy()
    planes.screen *= .1
    degrees = 4.5 if method=="guarded" else 4.7
    fraction = .55 if method in ("shared","guarded") else .65
    guarded = fan.constrain(planes,normal,degrees=degrees)
    near,knee = (.0007,.0003) if method=="room" else (.0006,.0004)
    job = broad.Intervals(guarded,v.z[y,x].astype(float),mean[y,x].astype(float),strength,
                          near=near,knee=knee,fraction=fraction)
    free = active[ids]
    matrix = broad.basis(xy,mask.shape,free,SPACING[method])
    out,costs = broad.solve(job,matrix)
    xyz = mesh.xyz.copy()
    xyz[ids[free]] = cam.unproject(np.column_stack((xy[free],out[free]))).astype("f")
    if not np.isfinite(xyz).all() or not np.array_equal(xyz[~active],mesh.xyz[~active]):
        raise ValueError("Invalid change outside the body samples")
    delta = np.abs(out[free]-z[free])*1000.
    note = dict(method=method,costs=costs,step=SPACING[method],knots=matrix.shape[1],
                nearMm=near*1000.,kneeMm=knee*1000.,original=job.fraction,degrees=degrees,
                active=int(active.sum()),changed=int(np.any(xyz!=mesh.xyz,axis=1).sum()),
                movementMm=np.percentile(delta,[50,95,100]).round(6).tolist())
    intended = np.zeros_like(v.z)
    intended[mask] = xyz[:int(mask.sum()),2]
    return replace(mesh,xyz=xyz),marks,intended,note
