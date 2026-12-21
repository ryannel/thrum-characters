"""Separate changes in the generated image from the effect of just one colour edge."""
import argparse
import copy
import cv2
import numpy as np
from PIL import Image

from h3_publish import bank, INDEX, ROOT, prepare_frame, h3
from h3_colour import extra_mark, pigment, RIMS
from h3_metrics import byte, subject_range, unit
from h3_sensitivity import compare
from h3_probe import signature


def probe_mask(shape):
    y,x=np.indices(shape)
    radius=np.hypot(x-.50*shape[1],y-.48*shape[0])/(.05*shape[1])
    return radius,(radius>.42)&(radius<1.10)


def analyse(crop,clean,arrays,proof):
    """Fixed support includes the entire fade in every variant, even if a ridge moves."""
    rgb=np.asarray(clean.resize(tuple(crop["size"])))
    n=arrays["normal_crop"]
    z=arrays["pointmap_crop"][:,:,2]
    # Hold the registration set fixed to reproduce the original experiment.
    # Its mark lies wholly inside clear skin, away from pigment transitions.
    fg=subject_range(rgb,z,unit(n),transition=False)
    fg=cv2.erode(fg.astype('uint8'),np.ones((7,7),np.uint8)).astype(bool)
    radius,annulus=probe_mask(fg.shape)
    if not fg[radius<1.2].all() or pigment(rgb)[radius<1.2].any():
        raise ValueError("Check probe separation from coverage and silhouette")
    span=np.ptp(np.percentile(z[fg],[1,99]))
    # Use the same distant points for scale/offset alignment across all pairs.
    stable=(radius>2.2)&fg
    tests={k:(arrays["normal_"+k],arrays["pointmap_"+k]) for k in RIMS}
    for _,q in tests.values():
        stable&=np.abs(q-z)<.85
    if stable.sum()<fg.sum()/2:
        raise ValueError("Insufficient common depth support")
    for name,fraction in RIMS.items():
        rgb1=extra_mark(clean,name)
        if proof[name]!={"fraction":fraction,"pixels":signature(rgb1)}:
            raise ValueError("Wrong pixels for a paired test")
        p,q=tests[name]
        stats,dn,dz=compare(n,z,p,q,annulus,stable,span)
        # Report both overall effects and the strongest two-pixel radial band.
        # This catches a softened line that has only moved into the circle.
        rings=np.floor(radius*.05*fg.shape[1]/2).astype(int)
        radial=[]
        for i in np.unique(rings[radius<1.38])[2:]:
            m=rings==i
            radial.append([int(2*i+1),round(float(np.median(dn[m])),4),round(float(np.median(dz[m])*100),4)])
        stats.update(radial=radial,normalPeak=max(radial,key=lambda r:r[1])[1],
                     depthPeak=max(radial,key=lambda r:r[2])[2],radius=round(.05*fg.shape[1],1))
        def heat(a,scale):
            img=cv2.applyColorMap(byte(a/scale),cv2.COLORMAP_INFERNO)[:,:,::-1].copy()
            img[~fg]=18
            return img
        yield name,rgb1,stats,heat(dn,12),heat(dz,.05)


def study(cache,book):
    base=ROOT/"even48"
    pins=book["files"][base.name]
    # Retain this report's framing metadata. Support, span and the actual
    # paired statistics are calculated independently by analyse().
    src=prepare_frame(cache,base.name,pins,book,current="archive")
    record=bank.read(base/"fields.json")
    crop=record["regions"]["_crop"]
    x,y,r,b=crop["box"]
    with Image.open(base/"image.png") as original:
        clean=original.crop((x,y,r,b)).resize(tuple(crop["input"]),Image.Resampling.LANCZOS)
    frames={}
    with np.load(base/"fields.npz",allow_pickle=False) as arrays:
        for label,marked,stats,n,z in analyse(crop,clean,arrays,record["rims"]):
            f=copy.deepcopy(src)
            f["images"]={k:bank.image(cache,np.asarray(img)) for k,img in
                         dict(before=clean,colour=marked,control=n,controlZ=z).items()}
            f["box"]=[x,y,r-x,b-y]
            f["placement"]={k:f["box"] for k in f["images"]}
            f["thumb"]=bank.image(cache,np.asarray(marked.resize((111,148))))
            d=int(100*RIMS[label])
            f["note"]=(f"Test disk on clear skin, with a fade over the outer {d}% of the radius."
                       if d else "Test disk on clear skin with a hard edge.")
            f["probe"]=dict(stats,fieldHash=pins["fields.npz"],inputs=[signature(clean),signature(marked)])
            for k in ("control","edge","camera","light","focusEyes","maps","ranges"):
                f.pop(k,None)
            frames[label]=f
            print(label,stats["boundary"],stats["away"],"peaks",stats["normalPeak"],stats["depthPeak"])
    return frames


def register(cache,frames,code,title,finding,*,seed=h3.SEED):
    role="h3-"+code
    data=dict(name="orla",role=role,kind="body",h3Study="Orla · "+title,frames=frames,
              views=list(frames),inputs={"seed":seed,"design":h3.DESIGN},stats={},finding=finding)
    ident=cache.blob(bank.encode(data),"json").split(".")[0]
    with bank.updating(bank.REVIEW/"catalog.json") as catalog:
        catalog["orla"][role]=dict(title="H3 · "+title,key=ident,views=data["views"],kind="body")
        if code.startswith("orbit") and all("window" in frame for frame in frames.values()):
            catalog["orla"][role]["sources"]={k:f["source"] for k,f in frames.items()}
    print(code,ident)
    return ident


def extent(im,navel):
    """Measure colour support on the full-resolution image. No opacity or anatomy inference."""
    w,h=im.size
    cx,cy=navel
    if not (.45*w<cx<.55*w and .34*h<cy<.44*h):
        raise ValueError("Check front landmarks")
    # ROI contains only the three isolated components. Areas count both
    # upper patches together, using the same blue chroma threshold.
    rgb=np.asarray(im.crop((cx-w//5,cy-h//5,cx+w//5,cy+h//6)).convert("RGB"))
    split=h//5
    ink=pigment(rgb)
    if ink[split-3:split+3].any():
        raise ValueError("No separation at navel")
    def components(a,n):
        _,labels,stats,_=cv2.connectedComponentsWithStats(a.astype('uint8'))
        ids=np.flatnonzero(stats[1:,4]>.00025*w*h)+1
        if len(ids)!=n:
            raise ValueError("Check blue regions")
        return np.isin(labels,ids)
    upper=components(ink[:split],2)
    lower=components(ink[split:],1)
    centre=w//5
    half=round(.02*w)
    def first(m):
        pixels=m[:,centre-half:centre+half]
        if not pixels.any(0).all():
            raise ValueError("Discontinuous centre")
        return int(np.median(pixels.argmax(0)))
    # Weak and strong boundary conditions bracket an airbrushed edge.
    a=rgb[split:].astype("int16")
    profile=a[:,:,2]-a[:,:,0]
    return dict(navel=list(navel),gap=first(lower),weak=first(profile>0),strong=first(profile>90),
                corner=int(np.argmax(lower.sum(1)>w*.01)),width=int(np.max(lower.sum(1))),
                upper=int(upper.sum()),lower=int(lower.sum()))


FRONTS=[("Original","even48",(2816,3351)),("Outward","fade48",(2816,3344)),
        ("Inward","inset48",(2823,3344)),("Level","compact48",(2823,3351)),
        ("Low","blend48",(2816,3351))]


def leading_edge(job,navel):
    """Top of the low mark, away from hip and leg occlusion contours."""
    from h3_metrics import boundary
    base=ROOT/job
    region=bank.read(base/"fields.json")["regions"]["_crop"]
    a,b,r,t=region["box"]
    with Image.open(base/"image.png") as original:
        im=original.crop((a,b,r,t)).resize(tuple(region["input"]),Image.Resampling.LANCZOS)
        rgb=np.asarray(im.resize(tuple(region["size"])))
    ink=pigment(rgb)
    h,w=ink.shape
    yy,xx=np.indices((h,w))
    line=int((navel[1]-b)*h/(t-b))
    top=ink[line:].argmax(0)+line
    part=(np.abs(xx-w/2)<.10*w)&(np.abs(yy-top[None,:])<=3)&(yy>line)
    with np.load(base/"fields.npz",allow_pickle=False) as data:
        n=unit(data["normal_crop"])
        z=data["pointmap_crop"][:,:,2]
        body=subject_range(rgb,z,n)
    result=boundary(n,z,ink,body,"Lower · top only",part)
    if not result:
        raise ValueError("Check upper margin")
    return result


def fronts(cache,book):
    from h3_quality import compare as diff
    frames={}
    previews={}
    original=bank.read(ROOT/"even48"/"graph.json")
    for label,job,navel in FRONTS:
        # Preserve the three- and five-way legacy RGB links. Generate
        # current map comparisons separately for the complete series.
        rec=prepare_frame(cache,job,book["files"][job],book,current="dark")
        if job!="even48" and diff(original,bank.read(ROOT/job/"graph.json"))!=["other"]:
            raise ValueError("Keep the portrait, seed, resolution and sampler fixed")
        if rec["guides"]!={"portrait.png":h3.PORTRAIT} or rec["study"]["view"]!="front":
            raise ValueError("Only direct portrait comparisons")
        with Image.open(ROOT/job/"image.png") as original_rgb:
            rec["extent"]=extent(original_rgb,navel)
        print(label,rec["extent"])
        frames[label]=rec
        if label in ("Low","Level") and rec.get("maps"):
            plain={k:v for k,v in book["files"][job].items() if not k.startswith("fields.")}
            previews[label]=dict(prepare_frame(cache,job,plain,book),extent=rec["extent"])
    return frames,previews


def publish():
    book=bank.read(INDEX)
    cache=bank.Cache(bank.BANK,False)
    register(cache,study(cache,book),"rims","Controlled edge softness",
             "The original image is fixed. Add one mark to clear skin, change only its inside transition and compare each prediction with the unmarked image. The actual coverings are identical in all four inputs.")
    title="Coverage on independent fronts"
    finding="Same portrait, seed and sampling. The coverage instruction changes. Inspect the middle, corners and chest area separately. The pose and shadows also move."
    frames,previews=fronts(cache,book)
    if len(frames)>3:
        register(cache,dict(list(frames.items())[:3]),"coverage48",title,finding)
    if previews:
        register(cache,dict(frames,**previews),"coverage48",title,finding)
    if all(f.get("maps") for f in frames.values()):
        for label,rec in list(frames.items()):
            job=rec["job"]
            rec=dict(prepare_frame(cache,job,book["files"][job],book,current=True),extent=rec["extent"])
            frames[label]=rec
            top=leading_edge(rec["job"],rec["extent"]["navel"])
            rec["edge"].append(top)
            print(label,top)
    register(cache,frames,"coverage48",title,finding)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    publish()
