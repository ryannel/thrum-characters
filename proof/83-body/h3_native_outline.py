"""Refit the free exterior to the saved photo, keeping every measured front hit."""
import argparse
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import h3_map_inspection as original
from h3_map_contact import assess
import h3_sensor_file as files
from h3_front_limits import current,read,front,HERE,encode,atomic,Surface
from h3_front_sections import read_build,BANK,HOME
from h3_hollow import rays,repeated_depth
from h3 import digest,SIZE
from h3_perimeter_fit import exterior
from h3_front_observe import angle
from h3_restore_audit import direction_checks
from h3_capture_samples import shape as grid_shape
from depth import matte
from depth.section import outward
from depth.rays import face_geometry
from depth.integration import pinned,dihedral,outline,contour
from raster import raster

FILE="native-outline.json"


def patch(st):
    """Take a connected collar around the exterior. Leave interior banks alone."""
    view,m=st.view,st.mesh
    screen=view.camera.project(m.xyz)
    n=len(m.xyz)
    ring=pinned.boundary(m.faces,n)
    outer=exterior(st.mask,ring,n)
    stable=np.zeros(n,bool)
    visible=view.valid&st.mask
    stable[m.faces[st.hit[visible]]]=True
    if np.any(st.support[outer]):
        raise ValueError("A marked point lies on the outer edge")
    # Include adjacent fixed faces for the relative normal check.
    touch=np.zeros(n,bool)
    touch[m.faces[outer[m.faces].any(axis=1)]]=True
    whole=np.flatnonzero(touch[m.faces].any(axis=1))
    ids,inv=np.unique(m.faces[whole],return_inverse=True)
    t=inv.reshape(-1,3)
    p=screen[ids]
    return SimpleNamespace(ids=ids,tri=t,q=p,globalFaces=whole,outer=outer[ids],
                           allowed=(outer&~stable)[ids],camera=view.camera)


def read_photo(st,p):
    book=read_build(BANK,read(HERE/"offset-study.json")["report"])
    maps=book["front"]["nativeMaps"]
    if (maps["photo"]!=st.receipt["photo"] or maps["inspection"]["mesh"]!=st.receipt["mesh"] or
            maps["samples"]!=st.receipt["samples"]):
        raise ValueError("Use the outline of this exposure and mesh")
    alpha=HOME/"review"/maps["outline"]
    if digest(alpha)+".png"!=alpha.name:
        raise ValueError("Wrong saved silhouette")
    with Image.open(alpha) as f:
        image=np.asarray(f)
    if list(image.shape[::-1])!=list(SIZE):
        raise ValueError("Wrong picture size")
    with Image.open(st.solver.folder/"image.png") as f:
        rgb=np.asarray(f.convert("RGB"))
    scan=matte.scans(rgb,matte.grid(st.view.foreground,rgb.shape[:2]))
    regions={name:item["box"] for name,item in maps["inspection"]["regions"].items()}
    keep=np.isfinite(scan.errors(image>=128))&np.isfinite(scan.errors(matte.grid(st.view.foreground,image.shape)))
    edge=outline.crossings(p.q[p.outer,:2],st.mask,image)
    ankle=int(np.floor(original.read_front(st.solver.spec).joints[13:15,1].min()))
    sensors={k:[item["size"],item["box"]] for k,item in maps["items"].items() if k!="torso"}
    for k in ("normal1024","normal1536"):
        sensors[k]=[maps["inputs"]["normal"][k]["size"],[0,0,*SIZE]]
    windows={k:[list(grid_shape(job)[1::-1]),job["box"]] for k,job in st.plan["jobs"].items() if k.startswith("held_")}
    windows["torso"]=[maps["items"]["torso"]["size"],regions["torso"]]
    return SimpleNamespace(image=image,scan=scan,boxes=regions,alpha=alpha.name,ankle=ankle,sensors=sensors,windows=windows,
        original=maps["inspection"]["regions"],keep=keep,edge=edge)


def preserve_agreements(st,p,photo,size=SIZE,box=None,*,score=None):
    """Do not switch any photo pixel on which both projections already agree.

    Match pixel centres on the native photograph, with no new observation
    weight. The protective margin is local to the conflicting edge segment.
    """
    a,b,c,d=box or (0,0,*SIZE)
    w,h=size
    if w==SIZE[0] and h==SIZE[1]:
        target=photo.image>=128
    else:
        u=a+((np.arange(w)+.5)*(c-a)/w).astype(int)
        v=b+((np.arange(h)+.5)*(d-b)/h).astype(int)
        target=photo.image[v[:,None],u]>=128
    cam=st.view.camera.resample(SIZE[0]/st.mask.shape[1])
    tri=p.tri
    def project(xyz):
        projected=cam.project(xyz[p.ids])
        projected[:,:2]=(projected[:,:2]+.5-[a,b])*[w/(c-a),h/(d-b)]-.5
        return projected
    original=project(st.mesh.xyz)
    old=raster(original,tri,w,h)[0]
    occupied=old>=0
    protect=occupied==target
    if score is not None:
        # The estimator and the photo cutout have different grids and edges.
        # A previously covered score still counts even outside the cutout.
        if score.dtype!=bool or score.shape!=target.shape:
            raise ValueError("Check original score mask on this sensor")
        protect|=score&occupied
    def violations(xyz):
        hit=raster(project(xyz),tri,w,h)[0]
        bad=protect&((hit>=0)!=occupied)
        if not bad.any():
            return np.empty(0,int)
        # The offending pixel lies either on an old or a new triangle.
        # Also bound its nearest free neighbours if the rim crossed a diagonal.
        y,x=np.nonzero(bad)
        known=np.r_[hit[bad],old[bad]]
        paths=np.unique(tri[known[known>=0]])
        active=np.flatnonzero(p.allowed)
        near=cKDTree(original[active,:2]).query(np.column_stack([x,y]),k=3)[1]
        return np.unique(np.r_[active[near.ravel()],paths])
    return violations


def solve(st,p,photo,*,amount=1.,strict=False,turns=1.,planar=True,protect_floor=False,
          limit=None,spread=0.,bend=0.,tilt=None,allowance=0.,guard=None,grids=False,scores=None):
    e=photo.edge
    change=np.where(e.inside if strict else e.found,e.target-e.position,0.)
    # A crossing is only known to within the footprint of a photo pixel.
    # Leave that much space on receding edges, with no outward dilation.
    if allowance:
        step=allowance*st.mask.shape[1]/SIZE[0]
        change=np.where(change<0.,np.minimum(0.,change+step),change)
    active=p.allowed.copy()
    active[p.outer]&=abs(change)>.002
    move=np.zeros((len(p.ids),2))
    move[p.outer]=change[:,None]*e.step
    fraction=np.where(active,amount,0.)
    if protect_floor:
        fraction*=np.clip((photo.ankle-p.q[:,1])/8.,0.,1.)
    start=p.q[:,:2]
    chain=contour.triples(p.tri,p.outer,p.outer)
    # The rim itself follows grid edges. Reject local folds and changes in
    # triangle ownership after *float32* export, including tied centre hits.
    for _ in range(14):
        xy=start+move*fraction[:,None]
        valid=outward(xy.astype("f"),p.tri)
        if valid.all():
            break
        ids=np.unique(p.tri[~valid])
        fraction[ids]*=.5
    else:
        raise ValueError("Non-projective outline")
    m,v=st.mesh,st.view
    locked=st.mask&v.valid
    if guard:
        checks=[preserve_agreements(st,p,photo)]
        if grids:
            sensors={**photo.sensors,**photo.windows} if grids=="all" else photo.sensors
            checks.extend(preserve_agreements(st,p,photo,size,box,score=(scores or {}).get(name))
                          for name,(size,box) in sensors.items())
    if tilt:
        active_face=p.allowed[p.tri].any(axis=1)
        reference=face_geometry(m.xyz[p.ids],p.tri[active_face])[0]
    for _ in range(22):
        xy=start+move*fraction[:,None]
        free=fraction>0.
        if planar:
            result,costs=outline.transfer(p.camera,p.q,xy,p.tri,free,turns=turns,chain=chain,bend=bend)
        else:
            result,costs=np.column_stack([xy,p.q[:,2]]),[]
        xyz=m.xyz.copy()
        xyz[p.ids[free]]=p.camera.unproject(result[free]).astype("f")
        if limit is not None:
            delta=np.linalg.norm(xyz[p.ids]-m.xyz[p.ids],axis=1)
            too_far=free&(delta>limit)
            if too_far.any():
                ratio=np.ones_like(fraction)
                ratio[too_far]=.85*limit/delta[too_far]
                if spread:
                    for _ in range(int(np.ceil(1./spread))):
                        ratio[chain[:,1]]=np.minimum(ratio[chain[:,1]],ratio[chain].min(axis=1)+spread)
                fraction*=ratio
                continue
        if tilt:
            faces=p.tri[active_face]
            error=angle(reference,face_geometry(xyz[p.ids],faces)[0])
            over=error>tilt
            if over.any():
                ids=np.unique(faces[over])
                fraction[ids]*=.5
                fraction[fraction<.02]=0.
                continue
        if not outward(p.camera.project(xyz[p.ids]).astype("f"),p.tri).all():
            raise ValueError("Flipped edge after rounding")
        hit,_,z=v.render(xyz,m.faces)
        bad=((hit>=0)!=st.mask)|(locked&((hit!=st.hit)|(z!=st.z)))
        bad|=st.mask&(abs(z.astype(float)-st.z)>files.TOLERANCE)
        if not bad.any():
            if guard:
                ids=np.unique(np.concatenate([test(xyz) for test in checks]))
                if len(ids):
                    if not free[ids].any():
                        raise ValueError("A fixed native ray changed")
                    fraction[ids]*=guard
                    fraction[fraction<.02]=0.
                    continue
            break
        changed=np.unique(np.r_[hit[bad],st.hit[bad]])
        offending=np.isin(p.globalFaces,changed[changed>=0])
        ids=np.unique(p.tri[offending])
        if not free[ids].any():
            raise ValueError("A fixed ray changed")
        fraction[ids]=0.
    else:
        raise ValueError("Unable to keep measured hits")
    if np.any(st.support[p.ids[free]]) or not np.array_equal(m.xyz[st.support>0],xyz[st.support>0]):
        raise ValueError("Modified a supported vertex")
    delta=np.linalg.norm(xyz[p.ids[free]]-m.xyz[p.ids[free]],axis=1)
    return replace(m,xyz=xyz),dict(requested=int(active.sum()),moved=int(free.sum()),
        movementMm=(1000.*np.percentile(delta,[50,95,100])).round(6).tolist(),loss=np.round(costs,8).tolist())


def rim(p,mesh):
    n=face_geometry(mesh.xyz[p.ids],p.tri)[0]
    axes=mesh.axes()[p.ids]
    i,j=dihedral.adjacent(p.tri).T
    a=p.outer[p.tri].any(axis=1)
    keep=a[i]|a[j]
    i,j=i[keep],j[keep]
    def bends(normals):
        e=angle(normals[i],normals[j])
        return dict(over5=int((e>5.).sum()),over20=int((e>20.).sum()),
                    degrees=np.percentile(e,[50,90,99,100]).round(5).tolist())
    xyz=mesh.xyz[p.ids]
    triples=contour.triples(p.tri,p.outer,p.outer)
    chords=contour.directions(xyz[triples])[0]
    turns=angle(*chords.transpose(1,0,2))
    return dict(pairs=len(i),planes=bends(n),shaded=bends(axes[p.tri].mean(axis=1)),
                contour=len(turns),sharp=int((turns>25.).sum()),
                degrees=np.percentile(turns,[50,90,99,100]).round(5).tolist())


def silhouette(st,mesh):
    camera=st.view.camera.resample(SIZE[0]/st.mask.shape[1])
    return raster(camera.project(mesh.xyz),mesh.faces,*SIZE)[0]>=0


def compare(photo,old,now):
    scan=photo.scan
    a,b=scan.errors(old),scan.errors(now)
    def misses(delta,select):
        return int((abs(delta[select])>2.).sum())
    def measure(name,box):
        x,y,u,v=box
        q=np.s_[y:v,x:u]
        before,after=old[q],now[q]
        target=photo.image[q]>=128
        selected=scan.clear&scan.select(box)&photo.keep
        original=selected&np.isfinite(a)
        common=original&np.isfinite(b)
        if int(original.sum())!=photo.original[name]["common"]:
            raise ValueError("Different native measurement positions")
        return dict(before=int((before!=target).sum()),after=int((after!=target).sum()),
            inward=int((before&~after).sum()),outward=int((after&~before).sum()),
            count=int(original.sum()),disappeared=int((original&~common).sum()),
            prior=misses(a,original),now=misses(b,common)+int((original&~common).sum()),
            repaired=int((common&(abs(a)>2.)&(abs(b)<=2.)).sum()),
            introduced=int((original&(abs(a)<=2.)&(~common|(abs(b)>2.))).sum()),
            cutSubject=int((before&~after&target).sum()),retractOutside=int((before&~after&~target).sum()),
            recoverSubject=int((~before&after&target).sum()),extendOutside=int((~before&after&~target).sum()),
            meanPx=round(float(abs(b[common]).mean()),5))
    return {k:measure(k,box) for k,box in photo.boxes.items()}


# The controls differ in one decision wherever feasible. Grids constrain
# occupancy using camera metadata alone. They never supply new directions.
SAFE=dict(protect_floor=True,limit=.003,spread=.2,tilt=5.)
TRIALS=dict(flat=dict(planar=False),within=dict(strict=True),
            half=dict(amount=.5),tangent=dict(turns=0.),preserve=dict(),
            ankle=dict(protect_floor=True),bounded=dict(protect_floor=True,limit=.0015),
            collar=dict(protect_floor=True,turns=4.,limit=.0015),
            gradual=dict(protect_floor=True,limit=.002,spread=.25),
            gentle=dict(protect_floor=True,limit=.003,spread=.2),
            curve=dict(protect_floor=True,bend=.03),
            curve2=dict(protect_floor=True,bend=.3),
            hinges4=dict(protect_floor=True,turns=4.),
            tight=dict(SAFE,tilt=2.),limited=SAFE,broad=dict(SAFE,tilt=10.),
            quarter=dict(SAFE,allowance=.25),halfpixel=dict(SAFE,allowance=.5),
            pixel=dict(SAFE,allowance=1.))
for grids,names in ((False,("conserve","protect","buffer")),
                    (True,("centres","guard","margin")),
                    ("all",("allcentres","guarded","protected"))):
    for name,value in zip(names,(0.,.25,.5)):
        TRIALS[name]=dict(SAFE,allowance=value,guard=.5,grids=grids)


def audit(names=None,*,save=False):
    st=current("hinges")
    v,m=st.view,st.mesh
    p=patch(st)
    photo=read_photo(st,p)
    e=photo.edge
    stats=dict(outer=int(p.outer.sum()),allowed=int(p.allowed.sum()),bracket=int(e.inside.sum()),
               found=int(e.found.sum()),distancePx=np.percentile(abs(e.position-e.target)*SIZE[0]/st.mask.shape[1],
                    [50,90,99,100]).round(5).tolist(),alpha=photo.alpha)
    print("Source",stats,flush=True)
    root=front.DEST/"native"
    root.mkdir(exist_ok=True,parents=True)
    mean=repeated_depth(st.solver,v)
    probes=direction_checks(st,SimpleNamespace(indices=p.ids,faces=p.tri,free=p.allowed),outline=photo.image)
    old=silhouette(st,m)
    fitted=front.geometry(v,st.mask,int((v.valid&~st.mask).sum()))
    result={}
    def evaluate(key,mesh,notes,token):
        if st.quality!=rays(v,mesh,st.mask,mean):
            raise ValueError("Different original measurements")
        current=silhouette(st,mesh)
        record=compare(photo,old,current)
        angles=rim(p,mesh)
        top=original.topology(current)
        output=dict(info=notes,mesh=token,outline=record,rim=angles,coverage=top)
        output["directions"]={k:sample(mesh) for k,sample in probes.items()}
        output["contact"]=assess(current,int(.75*len(current)),read(HERE/"contact-marks.json"),original.contour)
        result[key]=output
        print(key,"crossings",*[record[k]["now"] for k in ("frame","head","hand0","hand1","foot0","foot1")],
              "mask",record["frame"]["after"],"sharp",angles["sharp"],"adjacent",angles["planes"]["over5"],
              angles["shaded"]["over5"],"islands",top["subject"]["count"],top["background"]["count"],flush=True)
    evaluate("hinges",m,{},st.receipt["mesh"])
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for name in names or TRIALS:
            model,info=solve(st,p,photo,**TRIALS[name])
            path=Path(tmp)/(name+".glb")
            model.export(path,st.support)
            mesh,flags=Surface.reload(path)
            if (not np.array_equal(flags,st.support) or not np.array_equal(m.faces,mesh.faces)
                    or not np.array_equal(mesh.prior,m.prior) or not np.array_equal(mesh.xyz,model.xyz)):
                raise ValueError("Different export")
            token=digest(path)+".glb"
            evaluate(name,mesh,info,token)
            topology,chart=files.verify(fitted,mesh,st.z)
            hit,_,z=v.render(mesh.xyz,mesh.faces)
            locked=st.mask&v.valid
            if (not np.array_equal(hit[locked],st.hit[locked]) or
                    not np.array_equal(z[locked],st.z[locked])):
                raise ValueError("Measured first hits changed after export")
            frame=result[name]["outline"]["frame"]
            if TRIALS[name].get("guard") and (frame["cutSubject"] or frame["extendOutside"]):
                raise ValueError("Lost a photo agreement after export")
            if TRIALS[name].get("grids")=="all" and any(v["missInside"] for v in result[name]["directions"].values()):
                raise ValueError("An occupied sample inside the photo was lost after export")
            result[name].update(topology=topology,chart=chart,locked=int(locked.sum()))
            if save:
                atomic(root/token,path.read_bytes())
    return dict(schema=1,**st.receipt,stats=stats,cameras={**photo.sensors,**photo.windows},
                options={k:TRIALS[k] for k in result if k!="hinges"},methods=result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--save",action="store_true")
    cli.add_argument("--trials",nargs="+",choices=list(TRIALS))
    args=cli.parse_args()
    measured=audit(args.trials,save=args.save)
    if args.check:
        if measured!=read(HERE/FILE):
            raise ValueError("Different front outline study")
    else:
        atomic(front.DEST/FILE,encode(measured))
