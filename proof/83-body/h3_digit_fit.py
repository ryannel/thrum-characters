"""One-camera test of visible finger contacts on the exported hollow."""
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from depth.integration import contact
import h3_digit_tracks as tracks
import h3_front_folds as folds
import h3_front_occlusion as fold
import h3_supported_fit as support
from h3_sample_review import read_build, read, HERE, BANK, front, digest

RADIUS = 7
METHODS = {
    "joined": ("Joined", "Fit both sides with the full-body map on a continuous sheet."),
    "separate": ("Separate", "Fit the same slopes and range with open edges at four visible overlaps. Inspect the gaps in free orbit."),
    "fingers": ("Finger detail", "Keep the four edges open. Add directions from tight hand crops only where the full-body map supports them."),
}
CHOICE = "fingers"


def split(view, model, line, *, cut, radius=RADIUS):
    """Reuse the fold stencil on the subdivided head stamp and an open chart."""
    if not cut:
        return fold.stencil(view,model,line,cut=False,radius=radius)
    xy = view.camera.project(model.xyz)[:,:2]
    # Remove float32 export drift on the half grid only for finding crossings.
    xy = np.where(np.abs(xy*2-np.rint(xy*2))<.001,np.rint(xy*2)*.5,xy)
    pts,faces,parents,pairs,tip = fold.split_faces(model.xyz,model.faces,xy,line)
    x,y = int(round(line.curve[-1])),line.end
    step = contact.diagonal(view.foreground,x,y)
    diagonal = 0
    if step:
        pts,faces,extra,end = contact.separate(pts,faces,view.camera.project(pts)[:,:2],x,y,step)
        parents = np.r_[parents,extra]
        pairs = np.vstack([pairs,end])
        diagonal = len(end)
    faces = folds.anchor_faces(faces,int(view.foreground.sum()),len(model.xyz))
    extended = replace(model,xyz=pts,faces=faces,prior=np.zeros(len(pts),"f"))
    data = fold.stencil(view,extended,line,cut=False,radius=radius)
    data.update(tip=tip,pairs=pairs,diagonal=diagonal)

    def positive(q):
        return line.signed(*q.T)>step*np.clip(q[:,1]-line.end,0.,4.)

    # Two positions can have the same XY. Each one inherits the side of
    # its original endpoint, including at the diagonal opening.
    ids,p,seen = data["ids"],data["positions"],data["seen"]
    side = positive(p)
    new = ids>=len(xy)
    side[new] = positive(xy[parents[ids[new]-len(xy)]])
    data["side"] = side
    for bank in (True,False):
        source = np.flatnonzero(seen & (side==bank))
        if not len(source):
            raise ValueError("No visible support on one side")
        unknown = ~seen & (side==bank)
        _,slots = cKDTree(p[source]).query(p[unknown])
        data["grid"][unknown] = np.rint(p[source[slots]]).astype(int)
    return data


def apply(view, mesh, supported, height, normal, found, method):
    cut = method!="joined"
    reports,orders = [],[]
    count = int(view.foreground.sum())
    for line,info in found:
        stencil = split(view,mesh,line,cut=cut)
        mesh,history = folds.angular(view,height,normal,line,stencil,length=.006)
        record = dict(info,start=int(line.start),costs=history,diagonal=stencil.get("diagonal",0))
        reports.append(record)
        if cut:
            orders.append((line,stencil["pairs"],record))

    # GLB uses float32 positions. Test all pairs again after the last edit.
    mesh = replace(mesh,xyz=mesh.xyz.astype("f").astype(float))
    for line,pairs,r in orders:
        r.update(folds.separation(mesh,pairs,line.side))
    target = np.zeros_like(view.z)
    target[view.foreground] = mesh.xyz[:count,2]
    data = np.pad(supported,(0,len(mesh.xyz)-len(supported)))
    return mesh,data,target,dict(method=method,contacts=reports)


def source(photo, pins, token):
    previous = read(HERE/"support-fit.json")
    book = read_build(BANK,previous["report"])["front"]
    if (previous["source"]!=pins["image.png"] or previous["samples"]!=token or
            book["samples"]!=token or book["job"]!=photo.meta["job"]):
        raise ValueError("Different front or original fields")
    item = book["methods"]["floor"]
    row,mesh,marked = front.restore(item)
    if row["glb"]!=previous["methods"]["floor"]["mesh"]:
        raise ValueError("Changed original fitted surface")
    return item,mesh,marked


def candidates(cache, photo, solver, frame, pins, evidence, token, plan):
    item,mesh,marked = source(photo,pins,token)
    mask = support.contour.outline(photo,test_floor=True)
    excluded = int((photo.view.valid&~mask).sum())
    fitted = front.geometry(photo.view,mask,excluded)
    height,meta = support.body(cache,solver,frame,pins,token,photo.view)
    fields = list(tracks.windows(solver,fitted))
    found = tracks.locate(fitted,fields)
    fine = tracks.details(fitted,fields)
    code = support.dependencies()
    for path in (Path(__file__),Path(contact.__file__),Path(tracks.__file__),Path(fold.__file__),
                 Path(folds.__file__),Path(support.__file__),Path(support.contour.__file__),
                 HERE/"h3_front_transfer.py"):
        code[path.name] = digest(path)

    def solve(proposed, method):
        v = proposed.view
        return apply(v,mesh,marked,height,fine if method=="fingers" else v.normal,found,method)

    methods = {"floor":item}
    for key,label in METHODS.items():
        deps = dict(code=code,samples=token,base=item["build"],height=meta["key"])
        trial = dict(dependencies=deps,description=label)
        methods[key] = front.build(cache,photo,frame,pins,evidence,key,evidence["view"],
                                   trial=trial,solver=solve,projection=mask,excluded=excluded)
    return methods,dict.fromkeys(methods,mask)
