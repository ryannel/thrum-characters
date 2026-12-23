"""Audit one-cell contacts against the exposure, both GLBs and all saved grids."""
import argparse
from dataclasses import replace
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage

import h3_native_outline as a
import h3_native_review as prior
from depth.integration import aperture
from h3_front_sections import read, read_build, BANK, HOME, HERE, Cache, sealed, atomic, encode
from h3 import digest,SIZE

FILE="gap-audit.json"
PIN="gap-study.json"
ROOT=a.front.DEST/"native"


def scoring(maps):
    out={}
    for name,row in maps["items"].items():
        if name=="torso" and row["counts"]["Included"]==0:
            continue  # Independent torso check only.
        file=HOME/"review"/row["scoreMask"]
        if digest(file)+".png"!=file.name:
            raise ValueError("Wrong scoring mask")
        with Image.open(file) as im:
            active=np.array(im)>=128
        if list(active.shape[::-1])!=row["size"] or int(active.sum())!=row["counts"]["Included"]:
            raise ValueError("Different scoring samples")
        out[name]=active
    return out


def grid_test(camera,scale,xyz,faces,mid,size,box):
    """Project just the affected triangles into a window of a registered grid."""
    w,h=size
    x,y,u,v=box
    factor=np.array([w/(u-x),h/(v-y)])
    centre=(mid+.5-[x,y])*factor-.5
    radius=int(np.ceil(scale*max(factor)))+2
    origin=np.maximum(np.floor(centre).astype(int)-radius,0)
    end=np.minimum(np.ceil(centre).astype(int)+radius+1,size)
    if np.any(end<=origin):
        return None
    points=camera.project(xyz)
    points[:,:2]=((points[:,:2]+.5)*scale-[x,y])*factor-.5-origin
    return a.raster(points,faces,*(end-origin))[0]>=0,origin


def changes(camera,scale,mid,before,after,grids,score,alpha):
    result={}
    for name,(size,box) in grids.items():
        prev=grid_test(camera,scale,*before,mid,size,box)
        if prev is None:
            continue
        old,offset=prev
        now=grid_test(camera,scale,*after,mid,size,box)[0]
        if (now&~old).any():
            raise ValueError("A trimmed triangle added coverage")
        j,i=np.nonzero(old&~now)
        if not len(i):
            continue
        xy=np.column_stack([i,j])+offset
        i,j=xy.T
        x,y,u,v=box
        pos=((xy+.5)*[(u-x)/size[0],(v-y)/size[1]]+[x,y]).astype(int)
        fx,fy=pos.T
        hit=score[name][j,i] if name in score else np.zeros(len(xy),bool)
        result[name]=dict(xy=xy.tolist(),photo=pos.tolist(),inside=(alpha[fy,fx]>=128).tolist(),
                          scored=hit.tolist())
    return result


def cell(xy,faces,flags,gap):
    """Do not cross an existing cell edge or clip through measured ray centres."""
    local=gap.local(xy)
    inside=np.max(abs(local-.5),axis=1)<.501
    rows=np.flatnonzero(inside[faces].all(axis=1))
    ids,inv=np.unique(faces[rows],return_inverse=True)
    split=inside&(abs(local[:,0]-local[:,1])<.001)
    if not len(rows) or flags[split].any() or (split[faces].any(axis=1)&~inside[faces].all(axis=1)).any():
        raise ValueError("Unsupported diagonal required")
    return ids,rows,inv.reshape(-1,3)


def propose(st,m,xy,rgb,photo,grids,score,gap):
    """A fixed two-photo-pixel opening, plus narrower cuts for scored contacts."""
    scale=SIZE[0]/st.mask.shape[1]
    mid=gap.centre(scale)
    e=aperture.inspect(rgb,gap,scale)
    if not e.clear:
        raise ValueError("No clear colour path. Retain the original bank")
    ids,rows,faces=cell(xy,m.faces,st.support,gap)
    xyz=m.xyz[ids]
    normals=a.face_geometry(xyz,faces)[0]
    camera=st.view.camera
    def trial(width):
        cut=aperture.trim(camera,xyz,faces,gap,width,st.support[ids])
        if m.prior[ids[cut.cut]].any():
            raise ValueError("Explicit geometry constraint in gap")
        new=cut.xyz.astype("f").astype(float)
        planes=a.face_geometry(new,cut.faces)[0]
        shift=a.angle(normals[cut.parent],planes)
        where=changes(camera,scale,mid,(xyz,faces),(new,cut.faces),grids,score,photo.image)
        if "photo" not in where:
            raise ValueError("Trial too small to inspect")
        for record in where.values():
            i,j=np.array(record["photo"]).T
            distances=e.distance(rgb[j,i])
            record["difference"]=distances.round(3).tolist()
            if distances.max()>e.threshold:
                raise ValueError("A removed point may belong to a finger")
        notes=dict(width=width,angle=round(float(shift.max()),5),
            area=round(float(cut.fraction.min()),5),grids=where,
            measured=sum(sum(item["scored"]) for item in where.values()),
            replaces=int(len(cut.cut)),adds=int(len(new)-len(ids)))
        return cut,notes
    candidates=[trial(w) for w in (.40,.30,.24,.18,.12)]
    clear=next((k for k,(_,row) in enumerate(candidates) if not row["measured"]),None)
    if clear is None:
        raise ValueError("No safe trim for the scored hand grid")
    entry=dict(xy=list(gap.origin),step=list(gap.step),centre=mid.round(4).tolist(),
               background=e.background.round(3).tolist(),sides=e.sides.round(3).tolist(),
               threshold=round(e.threshold,3),pathError=round(e.maximum,3),
               choices=[row for _,row in candidates],selected=dict(keep=clear,colour=0))
    return entry,ids,rows,[cut for cut,_ in candidates]

def apply(m,support,proposals,choice):
    xyz,faces=m.xyz.copy(),m.faces.copy()
    extra_xyz,extra_faces=[],[]
    used=set()
    offset=len(xyz)
    for entry,ids,rows,cuts in proposals:
        if used.intersection(ids):
            raise ValueError("Touching cells require a joint solve")
        used.update(ids)
        cut=cuts[entry["selected"][choice]]
        extra=cut.xyz[len(ids):]
        assigned=np.r_[ids,np.arange(offset,offset+len(extra))]
        offset+=len(extra)
        xyz[ids[cut.cut]]=cut.xyz[cut.cut]
        faces[rows]=assigned[cut.faces[:len(rows)]]
        extra_faces.extend(assigned[cut.faces[len(rows):]])
        extra_xyz.extend(extra)
    model=replace(m,xyz=np.vstack([xyz,extra_xyz]).astype("f").astype(float),
                  faces=np.vstack([faces,extra_faces]),prior=np.pad(m.prior,(0,len(extra_xyz))))
    return model,np.pad(support,(0,len(extra_xyz)))


def review(st,photo,old,base,mesh,proposals,choice,token):
    """Repeat the geometry and scoring checks on the actual reload."""
    v=st.view
    locked=st.mask&v.valid
    fitted=a.front.geometry(v,st.mask,int((v.valid&~st.mask).sum()))
    topology,chart=a.files.verify(fitted,mesh,st.z)
    hit,_,z=v.render(mesh.xyz,mesh.faces)
    if (not np.array_equal(hit[locked],st.hit[locked]) or
            not np.array_equal(z[locked],st.z[locked]) or
            a.rays(v,mesh,st.mask,a.repeated_depth(st.solver,v))!=st.quality):
        raise ValueError("Measured first hits or original scores changed")
    result=a.silhouette(st,mesh)
    selected=[entry["choices"][entry["selected"][choice]] for entry,*_ in proposals]
    pixels=np.array([xy for row in selected for xy in row["grids"]["photo"]["xy"]])
    i,j=pixels.T
    if ((result&~base).any() or (base&~result).sum()!=len(pixels) or
            not (base&~result)[j,i].all() or len(np.unique(pixels,axis=0))!=len(pixels)):
        raise ValueError("Unexplained change on reloaded mesh")
    summary=a.compare(photo,old,result)
    removed=np.flatnonzero(old&~result&(photo.image>=128))
    if (summary["frame"]["extendOutside"] or
            not np.isin(removed,j*SIZE[0]+i).all()):
        raise ValueError("Lost a photo agreement outside a verified gap")
    return dict(topology=topology,chart=chart,mask=a.original.topology(result),mesh=token,
       locked=int(locked.sum()),outline=summary,reopened=removed.tolist(),
       touched=int(len(i)),scored=sum(row["measured"] for row in selected),
       replaced=sum(row["replaces"] for row in selected),
       added=sum(row["adds"] for row in selected),maxAngle=max(row["angle"] for row in selected))


def grid_coverage(st,mesh,grids):
    """Full-frame reraster at original pixel centres, including the scored exterior."""
    cam=st.view.camera.resample(SIZE[0]/st.mask.shape[1])
    q=cam.project(mesh.xyz)
    result={}
    for name,(size,box) in grids.items():
        if name=="photo":
            continue
        x,y,u,v=box
        w,h=size
        points=q.copy()
        points[:,:2]=(q[:,:2]+.5-[x,y])*[w/(u-x),h/(v-y)]-.5
        result[name]=a.raster(points,mesh.faces,w,h)[0]>=0
    return result


def compare_grids(before,after,grids,score,alpha):
    report={}
    for name,old in before.items():
        now=after[name]
        (w,h),(x,y,u,v)=grids[name]
        sx=x+((np.arange(w)+.5)*(u-x)/w).astype(int)
        sy=y+((np.arange(h)+.5)*(v-y)/h).astype(int)
        inside=alpha[sy[:,None],sx]>=128
        active=score.get(name,np.zeros_like(old))
        lost=old&~now
        report[name]=dict(covered=int((old&active).sum()),scored=int(active.sum()),
            priorMissing=int((~old&active).sum()),inside=int((old&inside).sum()),
            missInside=int((lost&inside).sum()),missOutside=int((lost&~inside).sum()),
            lostScored=int((lost&active).sum()),addedScored=int((~old&now&active).sum()),
            addedOutside=int((~old&now&~inside).sum()))
    return report


def counted(st,p,photo,score):
    model,info=a.solve(st,p,photo,**a.TRIALS[prior.CHOICE],scores=score)
    with tempfile.TemporaryDirectory(dir=a.front.DEST) as tmp:
        file=Path(tmp)/"counted.glb"
        model.export(file,st.support)
        token=digest(file)+".glb"
        atomic(ROOT/token,file.read_bytes())
        m,flags=a.Surface.reload(file)
    if (not np.array_equal(flags,st.support) or not np.array_equal(m.faces,st.mesh.faces) or
            not np.array_equal(m.xyz,model.xyz) or not np.array_equal(m.prior,st.mesh.prior)):
        raise ValueError("Different counted exterior")
    v=st.view
    locked=st.mask&v.valid
    fitted=a.front.geometry(v,st.mask,int((v.valid&~st.mask).sum()))
    a.files.verify(fitted,m,st.z)
    hit,_,z=v.render(m.xyz,m.faces)
    if not np.array_equal(hit[locked],st.hit[locked]) or not np.array_equal(z[locked],st.z[locked]):
        raise ValueError("Revised exterior changed a measured hit")
    return m,dict(mesh=token,info=info,rim=a.rim(p,m))


def audit():
    pin=read(HERE/prior.PIN)
    book=read_build(BANK,pin["report"])
    maps=book["front"]["nativeMaps"]
    info=maps["inspection"]["trial"]
    st=a.current("hinges")
    outline=read(HERE/a.FILE)
    path=HOME/"review"/info["mesh"]
    if (digest(path)+".glb"!=info["mesh"] or info["mesh"]!=outline["methods"][prior.CHOICE]["mesh"]
            or info["base"]!=st.receipt["mesh"] or info["alpha"]!=maps["outline"]):
        raise ValueError("Restore the photo contour study")
    m,flags=a.Surface.reload(path)
    if not np.array_equal(flags,st.support) or not np.array_equal(m.faces,st.mesh.faces):
        raise ValueError("Different input mesh")
    patch=a.patch(st)
    photo=a.read_photo(st,patch)
    with Image.open(st.solver.folder/"image.png") as f:
        rgb=np.asarray(f.convert("RGB"))
    grids=dict(outline["cameras"],photo=[list(SIZE),[0,0,*SIZE]])
    score=scoring(maps)
    ref=grid_coverage(st,st.mesh,grids)
    previous=compare_grids(ref,grid_coverage(st,m,grids),grids,score,photo.image)
    m,counted_fit=counted(st,patch,photo,score)
    passed=grid_coverage(st,m,grids)
    counted_fit["coverage"]=compare_grids(ref,passed,grids,score,photo.image)
    if any(v["missInside"] or v["addedOutside"] or v["lostScored"] for v in counted_fit["coverage"].values()):
        raise ValueError("Scored points or interior agreements moved")
    print("New exterior preserves every previously scored hit",flush=True)
    xy=st.view.camera.project(m.xyz)[:,:2]
    proposals=[propose(st,m,xy,rgb,photo,grids,score,gap) for gap in aperture.contacts(st.mask)]
    old=a.silhouette(st,st.mesh)
    base=a.silhouette(st,m)
    counted_fit["outline"]=a.compare(photo,old,base)
    frame=counted_fit["outline"]["frame"]
    if frame["cutSubject"] or frame["extendOutside"]:
        raise ValueError("Previously matched native pixel changed")
    methods={}
    with tempfile.TemporaryDirectory(dir=a.front.DEST) as tmp:
        for which in ("keep","colour"):
            model,support=apply(m,st.support,proposals,which)
            file=Path(tmp)/(which+".glb")
            model.export(file,support)
            mesh,flags=a.Surface.reload(file)
            if (not np.array_equal(support,flags) or not np.array_equal(mesh.prior,model.prior)
                    or not np.array_equal(model.xyz,mesh.xyz) or not np.array_equal(model.faces,mesh.faces)):
                raise ValueError("Different trim after export")
            token=digest(file)+".glb"
            row=review(st,photo,old,base,mesh,proposals,which,token)
            projected=grid_coverage(st,mesh,grids)
            row["coverage"]=compare_grids(ref,projected,grids,score,photo.image)
            incremental=compare_grids(passed,projected,grids,score,photo.image)
            for name,change in incremental.items():
                points=[entry["choices"][entry["selected"][which]]["grids"].get(name)
                        for entry,*_ in proposals]
                marked=[flag for q in points if q for flag in q["inside"]]
                if (change["missInside"]!=sum(marked) or change["missOutside"]!=len(marked)-sum(marked)
                        or change["addedOutside"] or change["addedScored"]):
                    raise ValueError("Whole-surface sensor hits differ from the local trim on "+name)
            if row["scored"]!=sum(item["lostScored"] for item in row["coverage"].values()):
                raise ValueError("Unexplained change in original score support")
            methods[which]=row
            print(which,row["mask"],"scored",row["scored"],"photo",row["touched"],
                  "inside",len(row["reopened"]),"plane",row["maxAngle"],flush=True)
            ROOT.mkdir(exist_ok=True,parents=True)
            atomic(ROOT/token,file.read_bytes())
    return dict(schema=1,**st.receipt,parent=pin["report"],start=info["mesh"],previous=previous,counted=counted_fit,
                cells=[r[0] for r in proposals],methods=methods)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    measured=audit()
    if args.check:
        if measured!=read(HERE/FILE):
            raise ValueError("Different hand opening study")
    else:
        atomic(a.front.DEST/FILE,encode(measured))
