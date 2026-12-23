"""Sample the sealed geometry on rays from the original photo's colour boundary."""
import numpy as np
from PIL import Image
from scipy import ndimage

from h3_arc_fit import pigment, face_geometry
from h3_front_observe import angle, unit
from h3_tangent_audit import SIZE, raster_camera, read
from h3_jaw_fit import at


def sample(mark, cam_scale, valid, mask_origin):
    """Trace short chords from native pixel centres along projected radii."""
    cy,cx = ndimage.center_of_mass(mark)
    y,x = np.nonzero(mark&~ndimage.binary_erosion(mark))
    radii = np.hypot(x-cx,y-cy)
    dy,dx = (y-cy)/radii,(x-cx)/radii
    t = np.array([-40,-28,-18,-6,6,18,28,40])+.5
    i,j = (np.rint(p[:,None]+d[:,None]*t).astype(int) for p,d in ((y,dy),(x,dx)))
    if min(i.min(),j.min(),mark.shape[0]-i.max()-1,mark.shape[1]-j.max()-1)<0:
        raise ValueError("Missing native margin")
    a,b = mask_origin
    u,v = (j+a+.5)/cam_scale-.5,(i+b+.5)/cam_scale-.5
    supported = ndimage.map_coordinates(valid.astype(float),[v,u],order=1)>.999
    # Test the two sides. The selection is blind to all normal and depth values.
    inside = mark[i,j]
    keep = supported.all(1)&inside[:,:4].all(1)&~inside[:,4:].any(1)
    if not keep.any():
        raise ValueError("No crossing on the native grid")
    tangent = np.column_stack([dy,dx,np.zeros(len(dy))])
    return i[keep],j[keep],u[keep],v[keep],tangent[keep]


def contrast(normals):
    # Five equal-length chords along each projected radius. The three
    # central chords cover the boundary and its two immediate neighbours.
    pairs = np.array([[0,1],[2,3],[3,4],[4,5],[6,7]])
    turn = angle(normals[:,pairs[:,0]],normals[:,pairs[:,1]])
    main,flanks = turn[:,1:4].max(1),turn[:,[0,4]].max(1)
    diff = main-flanks
    return dict(count=len(turn),large=int((diff>5.).sum()),severe=int((diff>10.).sum()),
                degrees=np.percentile(diff,[50,90,99]).round(6).tolist(),
                flank=np.percentile(flanks,[50,90]).round(6).tolist())


def native(study,mask,anchor):
    v = study.trial.view
    scale = SIZE[0]/v.z.shape[1]
    y,x = np.nonzero(mask)
    a,b,c,d = np.rint(np.array([x.min()-18,y.min()-18,x.max()+19,y.max()+19])*scale).astype(int)
    camera = v.camera.resample(scale,(a,b))
    with Image.open(study.solver.folder/"image.png") as original:
        mark = pigment(original.crop((a,b,c,d)).convert("RGB"))
    labels,count = ndimage.label(mark)
    if count!=1:
        mark = labels==np.bincount(labels.ravel())[1:].argmax()+1
    i,j,u,t,tangent = sample(mark,scale,v.valid&study.contact,(a,b))
    folder = study.solver.folder
    box = read(folder/"fields.json")["regions"]["_crop"]["box"]
    with np.load(folder/"fields.npz",allow_pickle=False) as raw:
        crop = at(raw["normal_crop"],u,t,shape=v.z.shape,box=box)
    whole = at(v.normal,u,t)
    if any((np.linalg.norm(h,axis=-1)<.75).any() for h in (whole,crop)):
        raise ValueError("Unmeasured native control")
    # Same mesh topology and projected rays for each method. Include an
    # additional guard ring. A face intersecting the patch must be kept.
    chart = camera.project(anchor.xyz)
    near = ((chart[:,0]>=-12)&(chart[:,1]>=-12)&(chart[:,0]<=c-a+12)&(chart[:,1]<=d-b+12))
    faces = anchor.faces[near[anchor.faces].any(1)]
    ids,tri = np.unique(faces,return_inverse=True)
    tri = tri.reshape(-1,3)
    def planes(mesh,axes):
        points = mesh.xyz[ids]
        hit,bc,_ = raster_camera(camera,camera.project(points),tri,c-a,d-b)
        k = hit[i,j]
        if (k<0).any():
            raise ValueError("A native comparison ray disappeared")
        w = bc[i,j]
        bar = np.concatenate((1.-w.sum(axis=2,keepdims=True),w),axis=2)
        n = face_geometry(points,tri)[0]@v.camera.R.T
        on_surface = axes[ids[tri[k]]]@v.camera.R.T
        clay = unit((on_surface*bar[:,:,:,None]).sum(2))
        return n[k],clay
    before,_ = planes(anchor,anchor.axes())
    def tangential(n):
        return np.degrees(np.arcsin(np.sum(n*tangent[:,None,:],axis=2).clip(-1.,1.)))
    def measure(mesh,axes):
        n,clay = planes(mesh,axes)
        central = n[:,2:6]
        delta = abs(tangential(n)-tangential(before))[:,2:6]
        return dict(planes=contrast(n),clay=contrast(clay),
                    along=np.percentile(delta,[50,90,99]).round(6).tolist(),
                    source=contrast(whole),crop=contrast(crop),
                    cropWithin=int((angle(central,crop[:,2:6])<=5.).sum()))
    return measure
