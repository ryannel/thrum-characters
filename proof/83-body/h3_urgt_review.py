"""One covered front, independent observations and a fixed camera. Offline only."""
import argparse
import itertools
from pathlib import Path
import json
from urllib.parse import urlencode

import cv2
import numpy as np
from PIL import Image

import h3_capture_front as src
import h3_urgt as run
from h3_urgt_worker import grid
import h3_nano_pair_maps as pair
from h3_nano_pair_maps import bank, URL, area, resize, interior, silhouette, pigment, exclude, MIRROR, unit
from h3_front_resolution import register, summary
from h3_front_observe import angle, distribution

PIN = src.HERE/"urgt-evidence.json"
SIZE = (5632,8448)
METHODS = {"sapiens":"Sapiens2 · Whole frame", "offset":"Sapiens2 · 4 offsets",
           "prior":"Before URGT · Small models", "standard":"URGT · Default grid",
           "dense":"URGT · Native windows", "repeat":"URGT · Windows +16 px",
           "precision":"URGT · Restore prior precision"}


def source():
    spec,pins,evidence = src.bundle("feather")
    v = src.read_front(spec,1).view
    with Image.open(run.SOURCE) as image:
        if image.size!=SIZE or pins["image.png"]!=run.IMAGE:
            raise ValueError("Check colour plane")
        rgb = np.asarray(image.convert("RGB").resize((1364,2046),Image.Resampling.LANCZOS))
    return v, rgb, pins


def calibrate(z, n, v):
    """Choose one global signed permutation and affine scale on alternating blocks."""
    if n.shape!=v.normal.shape or z.shape!=v.z.shape:
        raise ValueError("Check common grid")
    y,x = np.nonzero(interior(v.valid,8))
    train = (x//48+y//48)%2==0
    a = unit(n)[y,x]
    b = v.normal[y,x]
    corr = a[train].astype(float).T @ b[train].astype(float)
    perms = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1,-1),repeat=3):
            score = sum(signs[i]*corr[j,i] for i,j in enumerate(order))/int(train.sum())
            perms.append((score,order,signs))
    (score,order,signs),second = sorted(perms, reverse=True)[:2]
    vectors = a[~train][:,order]*np.array(signs)
    # The existing depth fitter expects the positive-away convention.
    polarity = -1 if np.corrcoef(z[y[train],x[train]],v.z[y[train],x[train]])[0,1]>0 else 1
    (scale,bias),held = register(z*polarity,v)
    return dict(order=list(order), signs=list(signs), cosine=round(float(score),7),
                nextCosine=round(float(second[0]),7), scale=float(scale)*polarity, bias=float(bias),
                train=int(train.sum()), held=dict(depth=held,normal=distribution(angle(vectors,b[~train]))))


def axes(n, cal):
    return n[...,cal['order']]*np.asarray(cal['signs'],'f')


def raw(name):
    if name=="prior":
        receipt=src.read(run.HOME/"standard/receipt.json")
        files=[run.HOME/"priors"/k for k in ("depth_prior.npy","normal_prior.npy")]
        if any(run.sha(f)!=receipt["priors"][f.name] for f in files):
            raise ValueError("Check prior source")
        z,n=[np.load(f, mmap_mode="r",allow_pickle=False) for f in files]
        if z.shape!=SIZE[::-1] or n.shape!=z.shape+(3,) or not np.isfinite(z).all() or not np.isfinite(n).all():
            raise ValueError("Invalid coarse predictions")
        return z,n,dict(seconds=None,grid=None,peakGiB=None)
    folder = run.HOME/name
    receipt = src.read(folder/'receipt.json')
    recipe = run.plan(name)
    run.verify(folder,recipe)
    if name!="standard" and receipt["priors"]!=src.read(run.HOME/"standard/receipt.json")["priors"]:
        raise ValueError("Expect identical coarse observations")
    z, n = [np.load(folder/k,mmap_mode="r",allow_pickle=False) for k in recipe["outputs"]]
    return z,n,receipt


def restore_precision(depth,prior):
    """Undo rounding of the additive prior after inference. Keep residuals fixed."""
    if depth.shape!=prior.shape or depth.dtype!=np.float32 or prior.dtype!=np.float32:
        raise ValueError("Check prior depth and grid")
    residual=prior-prior.astype("f2").astype("f")
    if not np.isfinite(residual).all():
        raise ValueError("Depth prior exceeds the working range")
    return depth+residual


def fields(name, v, rgb):
    if name=="sapiens":
        z,n,good = v.z,v.normal,v.valid
        meta = dict(common=pair.common_grid(z,n,good,rgb))
        return z,n,good,meta
    if name=="offset":
        import h3_capture_samples as samples
        from h3_phase_audit import combine
        spec,pins,_ = src.bundle("feather")
        folder = src.RAW/spec["job"]
        plan = samples.plan(folder,pins["image.png"],pins["fields.npz"])
        token = samples.verify(folder/"samples",plan)
        with np.load(folder/"samples/samples.npz",allow_pickle=False) as data:
            n=unit(data["normal1024"])
            base=combine([data["pointmap"+str(i)] for i in (0,2,1,3)])[:,:,2]
        (scale,bias),_=register(base,v)
        z=base*scale+bias
        good=resize(v.valid,z.shape)
        meta=dict(common=pair.common_grid(area(z),area(n),v.valid,rgb),samples=token,
                  scale=float(scale),bias=float(bias))
        return z,n,good,meta
    original="dense" if name=="precision" else name
    depth,normal,receipt = raw(original)
    cal=calibrate(area(depth),area(normal),v)
    if cal["order"]!=[0,1,2] or cal["signs"]!=[1,-1,-1] or cal["scale"]<=0:
        raise ValueError("Check URGT XYZ camera signs and relative depth")
    if name=="precision":
        prior,_,_=raw("prior")
        depth=restore_precision(depth,prior)
    z=depth*cal["scale"]+cal["bias"]
    n=normal*np.array(cal["signs"],'f')
    mask=resize(silhouette(rgb),depth.shape)
    valid=np.ones(v.valid.shape,bool)
    meta=dict(calibration=cal,common=pair.common_grid(area(z),area(n),valid,rgb),
              receipt=run.sha(run.HOME/("standard" if name=="prior" else original)/"receipt.json"), seconds=receipt["seconds"],
              peakGiB=receipt["peakGiB"], grid=receipt["grid"])
    if name=="precision":
        meta["correction"]="Restore the additive FP32 prior on the native grid. Keep the network residual, calibration and normals fixed."
        meta["seconds"]=None
    return z,n,mask,meta


def native(z,n,valid,rgb):
    foreground=silhouette(rgb)
    scale=float(np.ptp(np.nonzero(foreground)[0])*len(z)/(len(rgb)*pair.HEIGHT_M))
    radius=max(2, round(.008*scale))
    core=interior(foreground,8)
    safe=interior(valid,radius)
    report=dict(size=list(z.shape[::-1]),pxPerM=round(scale,3))
    for label,region in (("coverage",pigment(rgb)), ("clear",~exclude(rgb))):
        available=resize(core & region,z.shape)
        y,x=np.nonzero(safe & available)
        report[label]=dict(excluded=int(available.sum())-len(y),
                           **pair.agreement(z,y,x,n[y,x],scale,radius))
    return report


def display_mask(v,rgb):
    """Keep the original scoring mask. Show predicted eyes even on white sclera."""
    mask=silhouette(rgb)
    with np.load(src.RAW/"feather48/fields.npz",allow_pickle=False) as fields:
        eyes=fields["pose"][1:3]*[mask.shape[1],mask.shape[0],1.]
    covered=cv2.resize(v.valid.astype("f"),mask.shape[::-1],interpolation=cv2.INTER_LINEAR)==1
    return mask | src.eye_islands(mask,covered,eyes)


def preview(cache, z,n,reference,rgb,name):
    y,x=np.nonzero(reference)
    lo,hi=np.percentile(z[y,x],[.05,99.95])
    scale=float(np.ptp(np.nonzero(silhouette(rgb))[0])*len(z)/(len(rgb)*pair.HEIGHT_M))
    def write(gray):
        return bank.image(cache,gray)
    depth=np.zeros(z.shape,'uint8')
    depth[y,x]=np.clip(np.rint((z[y,x]-lo)*(254/(hi-lo)))+1,1,255).astype('uint8')
    images=dict(depth=write(depth))
    def vectors(a):
        return np.clip(np.rint((a*MIRROR+1)*127.5),0,255).astype("uint8")
    drawing=np.zeros(n.shape,"uint8")
    drawing[y,x]=vectors(n[y,x])
    images["normal"]=write(drawing)
    if name in run.JOBS:
        g=grid(name)
        for k,w in zip(("x","y"),g["box"]):
            a=drawing if k=="x" else drawing.transpose((1,0,2))
            a[:,g[k][1:]]=[235,175,32]
            a[:,np.array(g[k][:-1])+w-1]=[62,245,206]
        images["patch"]=write(drawing)
    drawing[:]=0
    y,x=np.nonzero(interior(reference,1))
    drawing[y,x]=vectors(pair.slopes(z,y,x,scale))
    images["slope"]=write(drawing)
    return images


DESCRIPTIONS={
    "precision":"Offline control on the native-window output. Add back the difference between the stored depth prior and its half-precision copy at each pixel. This only tests the additive term. The network still saw the rounded values. The same scale, normals and residuals remain in use.",
    "sapiens":"Sapiens2 5B sees the whole photo at once. The stored body maps are 682 × 1,023. Depth varies with the decoder’s pixel position. Inspect the slopes, then switch to 4 offsets.",
    "offset":"Sapiens2 5B uses the same full frame, padding shifted by 0, 1, 2 and 3 pixels. Undo each integer shift and average the four depths at each ray. One 1,024-row whole-frame normal prediction. No crop estimates or spatial filter.",
    "prior":"Depth Anything V2 Small (518 × 784) and Metric3D v2 Small (410 × 616 plus padding). The model returns both resized to the photo grid before refinement. The output size overstates how much the models saw.",
    "standard":"URGT processes 121 overlapping 704 × 1,056 windows, each resized to 518 × 518. Depth Anything V2 Small and Metric3D v2 Small supply the starting maps.",
    "dense":"URGT processes 216 overlapping 518 × 518 windows from one image. Each source pixel reaches the network at native spacing. Joint attention uses explicit portrait grid dimensions.",
    "repeat":"Same URGT weights, image, priors and 216 windows as Native windows. Interior starts moved 16 pixels down and right. Compare at the same landmarks to test stability."
}


def publish(name, v, rgb, pins):
    z,n,valid,meta=fields(name,v,rgb)
    stats=dict(meta,native=native(z,n,valid,rgb))
    cache=bank.Cache(bank.BANK,False)
    # On Sapiens use each stored field's availability. On the full-frame
    # predictions only the photo tells us where the figure ends.
    visible=valid if name in ("sapiens","offset") else resize(display_mask(v,rgb),z.shape)
    layers=preview(cache,z,n,visible,rgb,name)
    colour=cache.blob(run.SOURCE.read_bytes(),"png")
    thumb=Image.fromarray(rgb)
    thumb.thumbnail((150,150))
    source_data=src.read(src.HERE/"feather-evidence.json")
    metrics=source_data["metrics"]
    if colour!=run.IMAGE+".png" or source_data["photo"]!=run.IMAGE:
        raise ValueError("Check geometry source")
    a=stats["native"]["clear"]["centred"]
    b=stats["common"]["clear"]["centred"]
    note=(f"{METHODS[name]} · Median disagreement on clear areas is {a['median']:.2f}° on its own grid "
          f"and {b['median']:.2f}° at 1,023 rows. ")
    note+=dict(sapiens="Look for diagonal ripples in Slopes.",
               precision="The fine bands decrease. Jumps remain at window boundaries.",
               offset="The depth is more consistent. Check lids and finger gaps separately.",
               prior="The photo-sized output comes from much smaller inputs.",
               standard="Gold and mint lines in Patch boundaries show window starts and ends.",
               dense="Watch for abrupt changes at window boundaries.",
               repeat="Compare the same point after moving the windows.")[name]
    desc=DESCRIPTIONS[name]
    if name not in ("sapiens","offset"):
        desc+=" Signed relative depth uses one scale and offset fitted to Sapiens2 on half the interior blocks. Normal axes were verified against the same blocks. The photo supplies the display mask."
    if name in run.JOBS:
        desc+=" The model averages overlaps. Gold marks window starts and mint marks ends."
    desc+=" Brighter depth is nearer. The preview stretches contrast for each map. Slopes use centred differences on the saved floating-point values."
    frame=dict(job="feather48",source=run.IMAGE, graph=source_data["graph"],
               maps=stats.get("receipt",stats.get("samples",pins["fields.npz"])),
               study=dict(view="front",angle=[0,0],source="feather48",sampler=METHODS[name],prompt=desc,guides=[]),
               images=dict(colour=colour,**layers),thumb=bank.image(cache,np.asarray(thumb)),
               size=list(SIZE),crop=[0,0,*SIZE],box=metrics["box"],poseTargets=metrics["targets"],
               focusEyes=metrics["ruler"],seconds=meta.get("seconds"),note=note)
    row=dict(name="orla",role="h3-geometry",kind="body",h3Study=METHODS[name],
             geometryStudy=dict(method=METHODS[name],signed=pair.SIGNED,colour=run.IMAGE),
             views=["Front"],frames=dict(Front=frame),inputs=dict(design=source_data["inputs"]["signed.png"]),
             stats=stats,finding=note)
    key=Path(cache.blob(bank.encode(row),"json")).stem
    return key,stats


def links(keys,index):
    def link(a,b,region,l="normal",r="normal",**more):
        return URL+"&"+urlencode(dict(geometry=index,a=keys[a],b=keys[b],region=region,l=l,r=r,**more))
    return dict(face=link("offset","dense","Face"),
                cover=link("nano","dense","Torso"),
                hand=link("offset","dense","Hand"),
                slopes=link("sapiens","offset","Face","slope","slope"),
                stability=link("dense","repeat","Face"),
                shift=link("dense","repeat","Face","slope","slope"),
                corrected=link("dense","precision","Face","slope","slope"),
                edges=link("dense","dense","Face","patch","normal"),
                range=link("dense","dense","Face","slope","normal"),
                before=link("prior","dense","Face"),
                baseline=link("standard","dense","Face"),
                colour=link("dense","dense","Face","colour","normal"))


def publish_all():
    v,rgb,p=source()
    keys={}
    for name in METHODS:
        key,stats=publish(name,v,rgb,p)
        print(name,key,stats["common"]["clear"]["centred"]["median"],flush=True)
        keys[name]=key
    if not (bank.REVIEW/(pair.REVIEW+".json")).is_file():
        raise ValueError("Restore the Nano sheet with h3_nano_pair_maps.py --check")
    keys["nano"]=pair.REVIEW
    menu=dict(schema=1,source=run.IMAGE,methods=list(keys.values()))
    cache=bank.Cache(bank.BANK,False)
    # Restore links issued before adding the precision control as well.
    initial=dict(menu,methods=[v for k,v in keys.items() if k!="precision"])
    if Path(cache.blob(bank.encode(initial),"json")).stem!="9dd3cebdf587bd735996ab6ddad63033f377f103a8a9e777abe0f4f36eba8d12":
        raise ValueError("Original comparison changed")
    index=Path(cache.blob(bank.encode(menu),"json")).stem
    result=dict(source=p,methods=keys,index=index,links=links(keys,index))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=publish_all()
    if args.check and result!=src.read(PIN):
        raise ValueError("Geometry review differs from the checked study")
    (run.HOME/"review.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(result["links"]["face"])
