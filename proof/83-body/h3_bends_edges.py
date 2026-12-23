"""Changes of direction on the same pair of neighbouring triangles, across exports."""
import numpy as np
from scipy import ndimage

from h3_capture_checks import prepare
from h3_bends_fit import REGIONS, SIZE, crop_camera, bends
from depth.rays import face_geometry
from depth.integration import hinges, relief


def report(error,group):
    v = error[group]
    if not len(v) or not np.isfinite(v).all():
        raise ValueError("Check edge comparison")
    return dict(count=len(v),large=int((v>10.).sum()),
                degrees=np.percentile(v,[50,95,99,100]).round(5).tolist())


def differences(actual,target,a,b):
    # Express the length of the residual vector as the equivalent unit-vector turn.
    residue = actual-target
    gap = np.linalg.norm(residue[a]-residue[b],axis=1)
    return np.degrees(2.*np.arcsin(np.minimum(1.,.5*gap)))


def projected(mesh,cam,shape):
    """Use one connectivity, one camera and one set of test locations for all the candidates."""
    h,w = shape
    xy = cam.project(mesh.xyz)[:,:2]
    near = ((xy>=-8)&(xy<np.array([w,h])+8)).all(1)
    indices = np.flatnonzero(near[mesh.faces].any(axis=1))
    faces = mesh.faces[indices]
    return xy[faces].mean(axis=1),faces


def edges(study,models):
    view = study.trial.view
    frame = dict(shape=view.z.shape,camera=view.camera.record())
    prior = models["banks"]
    if any(not np.array_equal(m.faces,prior.faces) for m in models.values()):
        raise ValueError("Check candidate topology")
    result = {}
    with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        for name in REGIONS:
            field,_,box = study.fields[name]
            c = prepare(study.solver.folder,data,study.plan,name)
            cam = crop_camera(frame,SIZE,box,c.mask.shape)
            centre,faces = projected(prior,cam,c.mask.shape)
            *_,a,b = hinges.pairs(faces,len(prior.xyz))
            local = relief.unit(bends.sample(field,centre).astype(float))
            wide = relief.unit(bends.sample(c.adjusted,centre).astype(float))
            distance = ndimage.distance_transform_edt(c.local_mask)
            valid = ndimage.map_coordinates(distance,centre.T[::-1],order=1,mode="constant")>=4
            keep = valid[a]&valid[b]
            seen = ndimage.map_coordinates(c.inner,centre.T[::-1],order=0,mode="constant")
            reserve = seen[a]&seen[b]&((centre[a]//96==centre[b]//96).all(1))
            if name=="hand0":
                # Fixed window around the crease visible under opposed side light.
                mid = .5*(centre[a]+centre[b])
                window = keep&(np.abs(mid[:,0]-326)<47)&(np.abs(mid[:,1]-459)<73)
            rows = {}
            for key,mesh in models.items():
                planes = face_geometry(mesh.xyz,faces)[0]@cam.R.T
                used = differences(planes,local,a,b)
                row = dict(tight=report(used,keep),wider=report(differences(planes,wide,a,b),reserve))
                if name=="hand0":
                    row["crease"] = report(used,window)
                rows[key] = row
            result[name] = rows
    return result
