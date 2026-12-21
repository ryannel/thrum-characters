"""One direct Orla shoot to Phase 1 surfaces. No generator, template or network."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
POD = (HERE / "pipeline").is_dir()
ROOT = HERE if POD else HERE.parents[1]
RAW = HERE if POD else ROOT / ".cache/body83/turn"
HOME = ROOT / ".cache/sculpt81"
sys.path.insert(0,str(ROOT / "pipeline"))

import cv2
import numpy as np
from PIL import Image
from h3 import digest
from h3_colour import exclude, pigment, broad
from h3_block import VIEWS
from sculpt import fit, hull, job
from sculpt.evidence import orbit, Camera, View, iou
from sculpt.store import encode, key, atomic
from sculpt.surface import unit, Surface

LABELS = dict(front="Front",left45="L 45",left="Left",left135="L 135",rear="Rear",
              right135="R 135",right="Right",right45="R 45",high="High",low="Low")
HEIGHT = 1.71
BOUNDS = [.74, .99, .56]
DIM = (682,1023)
PINS = ("image.png","receipt.json","fields.json","fields.npz")


def read(path):
    return json.loads(path.read_bytes())


def describe(name, pins):
    """Check all four files even for a cached build. Never search for a similar source."""
    if not name.replace("_","").isalnum() or name not in pins:
        raise ValueError("Unregistered job")
    path=RAW/name
    for file in PINS:
        if digest(path/file)!=pins[name][file]:
            raise ValueError(f"Restore pinned {name}/{file}")
    meta=read(path/"receipt.json")
    fields=read(path/"fields.json")
    study=meta["study"]
    view=study["view"]
    if (study.get("source") not in {"direct","signed"} or meta["variant"]!=name
            or fields["view"]!=view or list(VIEWS[view])!=study["angle"]
            or fields["image"]!=pins[name]["image.png"] or fields["image"]!=meta["sha256"]
            or fields["sha256"]!=pins[name]["fields.npz"]
            or fields["models"]!=digest(HERE/"h3-turn-models.json")
            or fields["regions"]["full"]["size"]!=list(DIM)):
        raise ValueError("Camera or field mismatch for "+name)
    return dict(name=LABELS[view],job=name,angle=list(VIEWS[view]),span=HEIGHT,
                size=meta["size"],origin=meta.get("origin",{}).get("sheet"))


def largest(mask):
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype("uint8"))
    if len(stats)<2:
        raise ValueError("Missing subject")
    return labels==1+stats[1:,4].argmax()


def observed(rgb,n):
    # Back-facing predictions on background help reject the tiled paper pattern.
    # Require nearby appearance evidence. Retain the blue projected outline.
    a=rgb.astype("int16")
    ink=pigment(a)
    warm=(a[:,:,0]-a[:,:,2]>18)&(a[:,:,0]-a[:,:,1]>6)
    strong=warm|ink|(a.mean(2)<146)
    primary=largest(strong)
    if primary[[0,-1]].any() or primary[:,[0,-1]].any():
        from h3_colour import interior_figure
        # A glass floor or reflection connected to the figure can span the
        # frame. Drop achromatic dark pixels before closing internal holes.
        strong=interior_figure(rgb)
    surface=n[:,:,2]>.055
    kernel=np.ones((5,5),np.uint8)
    near=cv2.dilate(surface.astype('uint8'),kernel).astype(bool)
    near_colour=cv2.dilate(strong.astype('uint8'),kernel).astype(bool)
    combo=(strong&near)|(surface&near_colour)
    body=largest(cv2.morphologyEx(combo.astype("uint8"),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)))
    # Only small internal holes, never the gap between a hand and the body.
    _,pieces,stats,_=cv2.connectedComponentsWithStats((~body).astype("uint8"))
    body|=stats[pieces,4]<35
    return body,iou(body,largest(strong))


def read_view(spec):
    base=RAW/spec["job"]
    with Image.open(base/"image.png") as original:
        if list(original.size)!=spec["size"]:
            raise ValueError("Mismatched dimensions")
        rgb=np.asarray(original.convert("RGB").resize(DIM,Image.Resampling.LANCZOS))
    with np.load(base/"fields.npz",allow_pickle=False) as data:
        n=unit(data["normal"])
        p=data["pointmap"]
        joints=data["pose"]
    if p.shape!=n.shape or p.shape!=rgb.shape or not np.isfinite(p).all() or not np.isfinite(n).all():
        raise ValueError("Invalid maps")
    fg,independent=observed(rgb,n)
    y,x=np.nonzero(fg)
    if np.ptp(y)<.55*len(rgb) or x.min()==0 or x.max()==rgb.shape[1]-1:
        raise ValueError("Check outline "+spec["name"])
    height=np.ptp(y)
    scale=height/spec["span"]
    cx,cy=(x.min()+x.max())/2,(y.min()+y.max())/2
    cam=Camera(orbit(*spec["angle"]),scale,[cx,cy,0])
    inside=cv2.erode(fg.astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
    ok=inside&(n[:,:,2]>.16)
    z=p[:,:,2]
    # The point map axes are image right, image down, away. Normals already
    # use image right, up and towards. Keep a check independent of the prompt.
    valid=ok&(np.abs(z-np.median(z[ok]))<.85)
    sy,sx=np.nonzero(valid)
    real=np.ptp(np.percentile(p[:,:,1][valid],[2,98]))
    world=np.ptp(np.percentile(sy,[2,98]))/scale
    if real<.2 or not .4<world/real<2.5:
        raise ValueError("Unusable depth units")
    factor=float(world/real)
    z=((np.median(z[valid])-z)*factor).astype("f")
    z[~valid]=0
    v=View(spec["name"],cam,z,valid,n,foreground=fg)
    core=cv2.erode(valid.astype("uint8"),np.ones((9,9),np.uint8)).astype(bool)
    dy,dx=np.gradient(cv2.GaussianBlur(z,(5,5),1))
    # A front-facing height field has normal proportional to (-dz/dx, dz/dy, 1).
    corr=[float(np.corrcoef(s[core],n[:,:,i][core])[0,1]) for i,s in enumerate((-dx,dy))]
    if not np.isfinite(corr).all() or min(corr)<0:
        raise ValueError("Check gradient axes "+v.name)
    meta=dict(angle=spec["angle"],crop=[0,0,*spec["size"]],job=spec["job"],colourOverlap=independent,
              axisCorrelation=corr,depthScale=factor,heightPixels=int(height),
              wristHeights=[round(float(joints[k,1]),5) for k in (41,62)])
    return v, rgb, meta


def registration(views,bounds,axes=("Front","Left")):
    """Common low frequency depth calibration from cardinal silhouettes only."""
    from dataclasses import replace
    anchors=[v for v,rgb,m in views if v.name in axes]
    if len(anchors)!=2:
        raise ValueError("Both cardinal anchors must be in the fit")
    proxy,_=hull.extract(*hull.sample_grid(anchors,bounds,.012),.012)
    for v,rgb,meta in views:
        # Tilt in a monocular depth map can be larger than the depth of the
        # head. Estimate a single plane, never fit anatomical regions separately.
        hit,_,depth=v.render(proxy.xyz,proxy.faces)
        ok=(hit>=0)&v.valid&~exclude(rgb)
        if ok.sum()<500:
            raise ValueError("Too few overlapping pixels in "+v.name)
        y,x=np.indices(v.z.shape,dtype="f")
        u=(x-v.camera.offset[0])/v.camera.scale
        w=(y-v.camera.offset[1])/v.camera.scale
        design=np.c_[u[ok],w[ok],np.ones(ok.sum())][::5]
        d=(depth[ok]-v.z[ok])[::5]
        weights=np.ones_like(d)
        for _ in range(5):
            a,b,c=np.linalg.lstsq(design*weights[:,None],d*weights,rcond=None)[0]
            a,b=np.clip([a,b],-.25,.25)
            err=design@[a,b,c]-d
            weights=1/np.sqrt(1+(err/.035)**2)
        meta["plane"]=[float(a),float(b)]
        z=np.where(v.valid,v.z+a*u+b*w,0).astype("f")
        yield replace(v,z=z),rgb,meta


def adapter(recipe):
    views=[read_view(s) for s in recipe["cameras"]]
    # Withheld maps cannot change any fit observation. Their own arbitrary
    # zero is retained, so use silhouettes rather than held depth to compare.
    fit={s for s in recipe["fit"]}
    calibrated={o.name:(o,rgb,m) for o,rgb,m in registration(
        [p for p in views if p[0].name in fit],recipe["bounds"],
        recipe.get("alignment",{}).get("anchors",("Front","Left")))}
    for view in views:
        yield calibrated.get(view[0].name,view)


def carve(observations,recipe):
    """Bound the visual hull by the nearest observed surface along a ray.

    Range calibration is shared with the other stages. This only removes
    material in front of a predicted surface. It supplies no body template.
    """
    from scipy.ndimage import gaussian_filter, map_coordinates
    from raster import raster

    step = recipe["step"]
    strict = hull.sample_grid(observations,recipe["bounds"],step)
    original,_ = hull.extract(*strict,step)
    original.xyz=original.xyz.astype("f").astype(float)
    registered,_ = fit.register_ranges(original,observations)
    del original,strict
    jobs={s["name"]:s["job"] for s in recipe["cameras"]}
    def constrain(axes,field):
        proxy,_=hull.extract([a.ravel() for a in axes],field.copy(),step)
        ii=np.where(field>-3*step)
        xyz=np.column_stack([a.ravel()[k] for a,k in zip(axes,ii,strict=True)])
        limit=field[ii].copy()
        for v in registered:
            with Image.open(RAW/jobs[v.name]/"image.png") as original:
                rgb=np.asarray(original.convert("RGB").resize(DIM,Image.Resampling.LANCZOS))
            z,n=broad(rgb,v)
            # Protect thin structures and reduce the effect of grazing rays.
            # Estimate local thickness in the same camera as the constraint.
            h,w=v.z.shape
            proj=v.camera.project(proxy.xyz)
            first,_,near=raster(proj,proxy.faces,w,h)
            last,_,rev=raster(proj*[1,1,-1],proxy.faces,w,h)
            valid=v.valid&(first>=0)&(last>=0)
            facing=np.clip((n[:,:,2]-.16)/.5,0,1)
            weight=valid.astype("f")*(.2+.8*facing)
            def blur(image):
                return cv2.GaussianBlur(image,(0,0),3.)
            mass=blur(weight)
            mean=blur(weight*z)/np.maximum(mass,1e-6)
            # A single view cannot remove more than 43% of the ray span.
            # Low-confidence pixels keep the silhouette estimate.
            thick=np.where(valid,np.maximum(near+rev,0),0)
            cut=np.clip(near-mean-.75*step,0,np.minimum(.43*thick,.12))
            strength=np.clip(mass/.5,0,1)
            before=np.where(valid,near,0)
            depth=np.where(valid,before-strength*cut,1.)
            coord=v.camera.project(xyz)
            q=map_coordinates(depth,coord[:,[1,0]].T,order=1,mode="constant",cval=1.)
            limit=np.minimum(limit,q-coord[:,2])
        field[ii]=limit
        # A small blur in voxel space limits stair stepping at occlusion edges.
        return gaussian_filter(field,.75),np.zeros_like(field,dtype="uint8")
    return constrain


def recipe(name,book):
    config=book["fits"][name]
    group=book["groups"][config["group"]]
    cameras=[describe(k,book["files"]) for k in group["jobs"]]
    names=[s["name"] for s in cameras]
    withheld=set(config["withheld"])
    used=[k for k in names if k not in withheld]
    anchors=["Front",config.get("profile","Left")]
    if (anchors[1] not in {"Left","Right"} or not withheld<=set(names) or not set(anchors)<=set(used)
            or len(names)!=len(set(names)) or len(used)<3):
        raise ValueError("Check fit and validation cameras")
    inputs={k:{f:book["files"][k][f] for f in PINS} for k in group["jobs"]}
    inputs["selection"]=key([used,BOUNDS,anchors] if "profile" in config else [used,BOUNDS])
    inputs["coverage"]=digest(HERE/"h3_colour.py")
    # Range correction depends on this coarse proxy. Include it in registration.
    inputs["calibration"]=job.code("sculpt/hull.py")
    stages=[dict(id="strict",label="Silhouette intersection",settings={},
                 note="Only the common visual hull. Missing limbs indicate conflicting silhouettes.")]
    parent="strict"
    if len(used)>=5 or config.get("allowMiss"):
        parent="relaxed"
        protect=anchors if config.get("protectProfile") else ["Front"]
        stages.append(dict(id=parent,label="Allow one miss",settings=dict(rank=1,protect=protect),
                           note="Keep "+" and ".join(protect)+" fixed. Allow one other silhouette to disagree."))
    settings=dict(iterations=5)
    stages.extend([
        dict(id="raw",label="All valid fields",parent=parent,settings=settings,
             note="Depth and normal updates include the blue regions. Look for invented edges."),
        dict(id="guard",label="Pigment excluded",parent=parent,settings=settings,exclude="pigment",
             note="Same seed. Zero local field updates from blue and a 10 px border. The whole outline still counts."),
        dict(id="broad",label="Broad shape only",parent=parent,settings=settings,exclude="pigment",fieldFilter="broad",
             note="Blend coarse geometry through the colour region. Blue and a 10 px margin contribute no support. The shape there is inferred."),
    ])
    out=dict(subject="orla-h3-"+name,title=group["title"]+" · rough",task="3.1",inputs=inputs,
        layout=[len(names),1],pixels=list(DIM),range=1.,cameras=cameras,bounds=BOUNDS,step=config["step"],
        fit=used,scale="1.71 m assumed",rights="Private H3 Image study · Sapiens2 predictions",
        source="Orla · photographic turn",
        decision=f"{len(used)} fit. {len(withheld)} withheld. No human template. Common field scoring even under blue. "
                 "Judge held cameras by outline. Camera, depth scale and unobserved surfaces are inferred.",
        stages=stages)
    if config.get("carve"):
        policy=next(item["settings"] for item in stages if item["id"]==parent)
        out["priors"]={"depth":dict(source="Calibrated depth from fit cameras only",code=job.code("sculpt/fit.py"))}
        stages.extend([
            dict(id="carved",label="Depth seed",settings=policy,constraint="depth",
                 note="Trim the silhouette volume along visible rays before moving any vertices."),
            dict(id="volume",label="Refined depth seed",parent="carved",settings=settings,
                 fieldFilter="broad",exclude="pigment",
                 note="Same gradual filter on the depth seed. Measure the unused outlines again.")
        ])
    if len(used)>3 or "profile" in config:
        out["alignment"]=dict(anchors=anchors,step=.014)
    return out


def solve(name,plan=False,home=HOME):
    book=read(HERE/"h3-turns.json")
    cfg=recipe(name,book)
    report=job.run(cfg,home,plan=plan,adapter=adapter,constraints={"depth":carve},
                   exclusions={"pigment":exclude},field_filters={"broad":broad})
    if report["issues"]:
        raise ValueError(report["issues"])
    if not plan:
        report["evidence"]=audit(report,home)
        atomic(home/(name+".jsonl"),encode(report)+b"\n")
    return report


def audit(report,home):
    # Read the exported bytes. Hold the probe locations fixed in the input image.
    review=home/"review"
    info={}
    for stage,ident in report["builds"].items():
        record=read(review/(ident+".json"))
        mesh,_=Surface.reload(review/record["glb"])
        result={}
        for f in record["frames"]:
            name=f["name"]
            stats=record["stats"]["views"][name]
            rgb=cv2.imread(str(review/f["images"]["source"]))[:,:,::-1]
            mask=cv2.imread(str(review/f["images"]["mask"]),0)>0
            cam=Camera(**f["camera"])
            from raster import raster
            hit,_,z=raster(cam.project(mesh.xyz),mesh.faces,rgb.shape[1],rgb.shape[0])
            on=hit>=0
            result[name]=dict(overlap=round(float(stats["iou"]),4),used=f["used"],
                confidence=round(float(f["colourOverlap"]),4),effective=f.get("search",{}).get("angle",f["angle"]),
                coverage=round(float((on&mask).sum()/mask.sum()),4))
            if name=="Front":
                result[name]["border"]=border(z,on,pigment(rgb))
        info[stage]=dict(views=result,components=record["stats"]["topology"]["components"],
                         unsupported=record["stats"]["unsupported"],excluded=record.get("excludedPixels"))
    return info


def border(z,seen,ink):
    """Median absolute second difference across the blue boundary in the reloaded GLB."""
    from scipy.ndimage import distance_transform_edt
    signed=distance_transform_edt(ink)-distance_transform_edt(~ink)
    yy,xx=np.indices(z.shape)
    # Fixed chords approximately 20 mm long on the 1.71 m design.
    dy,dx=np.gradient(cv2.GaussianBlur(signed,(7,7),2))
    mag=np.maximum(np.hypot(dy,dx),1e-6)
    use=(signed>0)&(signed<1.5)
    rows=[]
    for label,side in (("chest",yy<.46*len(z)),("pelvis",yy>=.46*len(z))):
        y,x=np.nonzero(use&side)
        if not len(x):
            continue
        def values(at):
            q=np.rint(y+at*dy[y,x]/mag[y,x]).astype(int)
            p=np.rint(x+at*dx[y,x]/mag[y,x]).astype(int)
            ok=(q>=0)&(p>=0)&(q<len(z))&(p<z.shape[1])
            q,p=np.clip(q,0,len(z)-1),np.clip(p,0,z.shape[1]-1)
            return z[q,p],seen[q,p]&ok
        def curve(at):
            (a,s),(b,t),(c,u)=[values(r) for r in (at-5,at,at+5)]
            return 1000*np.abs(a-2*b+c),s&t&u
        edge,e=curve(0)
        near,n=curve(-13)
        far,m=curve(13)
        good=e&n&m
        if good.any():
            rows.append(dict(region=label,count=int(good.sum()),edge=round(float(np.median(edge[good])),3),
                             nearby=round(float(np.median(np.r_[near[good],far[good]])),3)))
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study")
    cli.add_argument("--plan",action="store_true")
    args=cli.parse_args()
    print(encode(solve(args.study,args.plan)).decode())
