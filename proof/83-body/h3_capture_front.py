"""Read a pinned front and its registered maps through the original head stamp.

The camera for a single photograph comes from its own projected outline. Neither
the pose drawing nor any other view supplies a vertex. No provider is contacted.
"""
from dataclasses import replace
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

from h3_body import DIM, RAW, HEIGHT, HERE, Camera, read, read_view, digest
from h3_cameras import Reading, prepare_front, range_axes, silhouette
from h3_local_relief import resample
from h3_framed_review import pin
from h3_source_fields import plan, verify_return
from h3_colour import exclude
from h3_front_transfer import body, sheet
from sculpt.sequence import complete

DEFAULTS = {
    "previous": ("Raw depth", "Pass through every supplied range sample. Look for ripples on the face and legs."),
    "joint": ("Depth and normals", "Integrate directions against measured range on the head grid. No local predictions or smoothing of the observations."),
}


def bundle(name):
    """Expose a separate, verified entry in the layout used by the head tools."""
    evidence = read(HERE / "cover-evidence.json")[name]
    source = read(pin(name))
    job, record, _, folder = plan(name)
    if (verify_return(record, folder) != evidence["maps"] or source["view"] != evidence["source"]
            or source["photo"] != record["sha256"] or source["graph"] != record["graph"]
            or source["inputs"] != record["inputs"]
            or record["study"]["angle"] != [0, 0] or record["size"] != [5632, 8448]
            or record["variant"] != job.NAME or not job.NAME.isalnum()):
        raise ValueError("Check pinned front, camera, inputs and map sources")
    files = {"image.png": folder.parent / "image.png", "receipt.json": folder.parent / "receipt.json",
             "fields.json": folder / "fields.json", "fields.npz": folder / "fields.npz"}
    hashes = {k:digest(f) for k,f in files.items()}
    path = RAW / job.NAME
    RAW.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=RAW) as tmp:
            stage = Path(tmp)/"inputs"
            stage.mkdir()
            for k,f in files.items():
                os.link(f, stage/k)
            stage.rename(path)
    if path.is_symlink() or any((path/k).is_symlink() or digest(path/k)!=v for k,v in hashes.items()):
        raise ValueError("Restore the exact front bundle")
    return dict(name="Front", job=job.NAME, angle=[0,0], span=HEIGHT, size=record["size"]), hashes, evidence


def eye_islands(mask, covered, eyes):
    """Keep whites of the eyes when they fell below the skin colour threshold.

    Only a completely enclosed patch, inside one detected eye, with measured
    depth everywhere at the original grid can qualify. Never close a hand gap.
    """
    eyes = np.asarray(eyes)
    if covered.shape!=mask.shape or eyes.shape!=(2,3) or not np.isfinite(eyes).all():
        raise ValueError("Check registered eye masks and joints")
    add = np.zeros_like(mask,bool)
    distance = np.linalg.norm(eyes[0,:2]-eyes[1,:2])
    if np.min(eyes[:,2]) < .5 or not .015*len(mask)<distance<.09*len(mask):
        return add
    count,labs,stats,_ = cv2.connectedComponentsWithStats((~mask).astype("uint8"),connectivity=8)
    span = distance * .25
    for k in range(1,count):
        x,y,w,h,area = stats[k]
        if not (x and y and x+w<mask.shape[1] and y+h<mask.shape[0] and max(w,h)<=span):
            continue
        iy,ix = np.nonzero(labs[y:y+h,x:x+w]==k)
        iy,ix = iy+y,ix+x
        if (covered[iy,ix].all() and
                any(np.max(np.hypot(ix-u,iy-v))<=span for u,v,_ in eyes)):
            add[iy,ix] = True
    return add


def refine_mask(coarse, photo):
    """Change membership only. Use the same bilinear sampling as the first grid."""
    src,v = coarse.view,photo.view
    size = v.z.shape[::-1]
    def up(a):
        return cv2.resize(a.astype("f"),size,interpolation=cv2.INTER_LINEAR)
    add = eye_islands(v.foreground,up(src.valid)==1,photo.joints[1:3])
    z,n = v.z.copy(),v.normal.copy()
    if add.any():
        z[add] = up(src.z)[add]
        dirs = up(src.normal)[add]
        n[add] = dirs/np.linalg.norm(dirs,axis=1,keepdims=True)
    view = replace(v,z=z,normal=n,foreground=v.foreground|add,valid=v.valid|add)
    meta = dict(photo.meta,inside=int(view.foreground.sum()),usable=int(view.valid.sum()),
                restoredEyeRays=int(add.sum()))
    return replace(photo,view=view,meta=meta)


def read_front(spec, factor=2, *, original=False):
    """Same calibration as h3_cameras.read_photo for a separately pinned capture."""
    v,rgb,meta = read_view(spec)
    mask = silhouette(rgb)
    y,x = np.where(mask)
    if min(x.min(),y.min(),len(mask)-1-y.max(),mask.shape[1]-1-x.max()) < 2:
        raise ValueError("Check clipped front")
    with np.load(RAW/spec["job"]/"fields.npz",allow_pickle=False) as data:
        joints = data["pose"]*np.array([*DIM,1.])
        axes = range_axes(data["pointmap"],data["pose"])
    valid = mask & v.valid
    meta.update(pointAxes=axes,span=HEIGHT,inside=int(mask.sum()),usable=int(valid.sum()),
                colourHeight=int(np.ptp(y)))
    camera = Camera(v.camera.R,np.ptp(y)/HEIGHT,[(x.max()+x.min())*.5,(y.max()+y.min())*.5,0.])
    v = replace(v,foreground=mask,valid=valid,camera=camera)
    coarse = Reading(v,rgb,joints,meta)
    photo = resample(coarse,factor)
    return prepare_front(photo if original or factor==1 else refine_mask(coarse,photo))


def stamp(photo, heights, detail):
    v = photo.view
    mesh = sheet(v,heights)
    support = np.zeros(len(mesh.xyz),"f")
    count = int(v.foreground.sum())
    support[:count] = (v.valid & ~exclude(photo.rgb))[v.foreground]
    return mesh,support,heights,detail


def solve(photo, method):
    v = photo.view
    if method not in DEFAULTS:
        raise ValueError("Unknown front method")
    z,n = complete(v)
    heights = z if method=="previous" else body(v,z,n)
    return stamp(photo,heights,dict(used="whole",method=method))
