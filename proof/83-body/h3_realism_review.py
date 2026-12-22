"""Replay Orla's private front comparisons. Never contacts a model or the network."""
import argparse
import json

import cv2
import numpy as np
from PIL import Image

import h3_realism as job
import h3_realism_plain as plain
import h3_realism_subtle as subtle
from h3_publish import bank, URL
from h3_colour import pigment
from h3_front_bias import centres, local, contrast, compare_spots
from h3_front_observe import finger_gaps, thigh_gap
from h3_light import neck_shade
from h3_metrics import exposure, iou
from h3_outline import silhouette, outline_error
from h3_quality import signal
from sculpt.store import atomic, key

CONTROL="blend48"
HEAD=local.BOXES["head"]
PROBE=job.read(job.h3.HERE/"h3-turns.json")["eyes"][CONTROL]
HISTORY="ffc829f3b0904c67c727c45437647eea9dc5c661d36d48efdd8be21ccbedaa77"
RECEIPT="6e1607e7477ea747e4813682c3ce6fa0c8d7b08f064fbc003bc0c687bdc207de"
ORIGINAL_VIEW="efcdde66abbea119601aae04d1b1579655411fd446f4f7bbe2d6b2ca3e31c64d"
RENDERS={
    job.NAME:dict(worker=job,label="Retake",prefix="",receipt=RECEIPT,
        measures="8c4897fdc588ed75769a80d881143268eeaddbd3e99cd8b1122ad2348192b0d8",
        view="d24ca157efb1fd5a16354f26cfddcb3b746aa185eae1203da748e353cc3bb16b",
        note="Reject B for Orla. A crop of A also guided the face. The freckle pattern persists, "
             "but the new forehead and lower lid lines make her look older. They are invented."),
    subtle.NAME:dict(worker=subtle,label="Restrained",prefix="subtle-",
        receipt="a3647dd0b12eb094d35a9f8dcf9930c337feceffbd9475f5f5eb32c9866470d7",
        measures="5f0700933277811ffb8b765968d81cf7454a965f7004e08141977dfab640e1f6",
        view="3d8af290cc9287106c4621f3630b699ab5898b53f880083805ae6d169b978936",
        note="The softer prompt gives B a more believable face, but the neck is covered in repeated "
             "ridges. Keep A for fitting. New skin detail remains unverified."),
    plain.NAME:dict(worker=plain,label="Plain",prefix="plain-",
        receipt="cb7937400629c0d9e7db35ea8fa4325cc79b7a0fc7e4bd2e8804dd0a50e9dc16",
        measures="bda836dda4106e6efb0b40bdf27c96762e65849db456d90f1039f881e3ff5582",
        view="41aa32f06128272a3e34e8f89482da111c132b9f9f541171ccd5f6eefb2b7bf9",
        note="B leaves out the sentence about neck and hand texture. The repeated neck ridges disappear. "
             "Her cheeks and chin have darker marks, and the neck shadow remains. Keep A for fitting."),
}


def pupils(image,probe):
    """Two dark components near the original eyes. Require visual confirmation."""
    x,y,d=probe
    positions=[]
    for side in (-1,1):
        cx=x+side*d//2
        l,t=cx-120,y-155
        rgb=np.asarray(image.crop((l,t,cx+120,y+155)))
        _,_,stats,mids=cv2.connectedComponentsWithStats((rgb.max(2)<32).astype("uint8"))
        good=(stats[:,4]>=60)&(stats[:,4]<=600)&(stats[:,2:4].min(1)>=7)&(stats[:,2:4].max(1)<=35)
        if good.sum()!=1:
            raise ValueError("Check eye centres at native scale")
        positions.append(mids[good][0]+[l,t])
    return np.round(positions,2)


def ruler(eyes):
    return np.rint([*eyes.mean(0),np.linalg.norm(eyes[1]-eyes[0])]).astype(int).tolist()


def register(face,source,other):
    """Only for measuring shifts. Map source eye centres to their partners."""
    x,y=source[1]-source[0]
    u,v=other[1]-other[0]
    a,b=(x*u+y*v)/(x*x+y*y),(x*v-y*u)/(x*x+y*y)
    matrix=np.array([[a,-b],[b,a]])
    off=other.mean(0)-HEAD[:2]-matrix@(source.mean(0)-HEAD[:2])
    return cv2.warpAffine(face,np.c_[matrix,off],face.shape[1::-1],
                          flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)


def landmarks(source,other,probe):
    """Local shift after matching the two pupils. A correlation is not identity."""
    x,y,d=probe
    left,top=HEAD[:2]
    windows=dict(nose=(0,.59),lipL=(-.40,.96),lipR=(.40,.96),earL=(-1.15,.22),
                 earR=(1.15,.22),chin=(0,1.66),lidL=(-.50,0),lidR=(.50,0))
    result={}
    for name,(u,v) in windows.items():
        a,b=round(x+u*d-left),round(y+v*d-top)
        w,h,r=round(.24*d),round(.18*d),round(.18*d)
        ref=source[b-h:b+h,a-w:a+w]
        dst=other[b-h-r:b+h+r,a-w-r:a+w+r]
        corr=cv2.matchTemplate(dst,ref,cv2.TM_CCOEFF_NORMED)
        _,score,_,(i,j)=cv2.minMaxLoc(corr)
        result[name]=dict(atOrigin=round(float(corr[r,r]),3),best=round(score,3),
                          shift=[i-r,j-r],atLimit=max(abs(i-r),abs(j-r))==r)
    return result


def spot_contrast(face,selected):
    """Same 62 spots and 248 neighbours as the relief audit, then allow drift.

    Fit a small local shift on one half of a checkerboard. Assess that shift
    on the other half. This avoids counting a free search for a dark pixel
    inside each freckle as a correct match.
    """
    small=np.asarray(Image.fromarray(face).resize((768,1024),Image.Resampling.BOX),float)
    dark=contrast(small[:,:,1],5)
    report=compare_spots(dark,selected)
    y,x=np.nonzero(selected)
    train=(x//24+y//24)%2==0
    def score(i,j):
        return (np.median(dark[y[train]+j,x[train]+i]),-i*i-j*j)
    offsets=((i,j) for i in range(-6,7) for j in range(-6,7))
    dx,dy=max(offsets,key=lambda p:score(*p))
    held=np.zeros_like(selected)
    held[y[~train]+dy,x[~train]+dx]=True
    report.update(shiftNative=[2*dx,2*dy],held=compare_spots(dark,held))
    return report


def detail(patch):
    """Native 8-bit green. Count short horizontal troughs, not 'pores' or relief."""
    a=patch.astype(float)
    if a.ndim!=2 or min(a.shape)<16:
        raise ValueError("Expected a patch of native intensity samples")
    def rms(k):
        diffs=a[:,k:]-a[:,:-k]
        return round(float(np.sqrt(np.mean(diffs**2))),3)
    trough=np.minimum(a[:-8],a[8:])-a[4:-4]>=4
    _,_,stats,_=cv2.connectedComponentsWithStats(trough.astype("uint8"))
    w,h=stats[1:,2:4].T
    return dict(adjacent=rms(1),four=rms(4),longest=int(w[w>=2*h].max(initial=0)),
                horizontal=int(((w>=24)&(w>=2*h)).sum()))


def native(image,probe):
    """Use dimensions in eye spacings. No resizing or normalisation of samples."""
    x,y,d=probe
    def read(l,t,r,b):
        box=tuple(round(q) for q in (x+l*d,y+t*d,x+r*d,y+b*d))
        a=np.asarray(image.crop(box))
        return detail(a[:,:,1])
    return dict(forehead=read(-.67,-1.16,.67,-.56),
                underL=read(-.76,.115,-.26,.28),underR=read(.26,.115,.76,.28),
                cheekL=read(-.76,.30,-.26,.57),cheekR=read(.26,.30,.76,.57),
                paper=read(-4.67,-1.16,-3.33,-.56))


def widths(mask):
    """Projected spans only. At chest height the arms and torso can touch."""
    occupied=np.flatnonzero(mask.any(1))
    mid=mask.shape[1]//2
    result={}
    for label,t in (("chestWithArms",.265),("waist",.35),("hips",.49)):
        middle=round(occupied.min()+np.ptp(occupied)*t)
        values=[]
        for row in mask[middle-4:middle+5]:
            runs=np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2)
            if label=="chestWithArms":
                values.append(runs[-1,1]-runs[0,0])
            elif len(runs)==3 and runs[1,0]<=mid<runs[1,1]:
                values.append(runs[1,1]-runs[1,0])
        result[label]=int(np.median(values)) if len(values)==9 else None
    return result


def inspect(path):
    with Image.open(path/"image.png") as image:
        eyes=pupils(image,PROBE)
        probe=ruler(eyes)
        rgb=np.asarray(image.resize((1364,2046),Image.Resampling.LANCZOS))
        mask=silhouette(rgb)
        blue=pigment(rgb)&mask
        y,x=np.nonzero(mask)
        box=np.array([x.min(),y.min(),1+np.ptp(x),1+np.ptp(y)])
        box=np.rint(box*image.width/rgb.shape[1]).astype(int).tolist()
        values=signal(image)
        metrics=dict(pupils=eyes.tolist(),ruler=probe,box=box,widths=widths(mask),
                     light=exposure(image,probe),neck=neck_shade(image,probe),
                     backgroundRMS=round(float(np.sqrt(np.mean(values**2))),3),
                     detail=native(image,probe))
        head=np.asarray(image.crop(HEAD))
        band=np.asarray(image.crop((0,3700,image.width,6100)))
        red=band[:,:,0].astype("int16")
        warm=(red-band[:,:,2]>18)&(red-band[:,:,1]>6)
    return metrics,eyes,head,mask,blue,warm


def chords():
    """Reference joint coordinates, including the original pixel-centre convention."""
    path=job.ORIGINAL/"fields.npz"
    book=job.read(job.h3.HERE/"h3-turns.json")
    if job.h3.digest(path)!=book["files"][CONTROL]["fields.npz"]:
        raise ValueError("Restore the original front landmark file")
    with np.load(path,allow_pickle=False) as data:
        return (data["pose"][:,:2]*np.array([682,1023])+.5)*(5632/682)-.5-[0,3700]


def gaps(warm,points):
    """Same fixed chords in both photos. Abstain if their ends miss a finger."""
    try:
        fingers=finger_gaps(warm,points)
    except ValueError:
        fingers=None
    thigh=thigh_gap(warm,points)
    thigh["row"]+=3700
    return dict(fingers=fingers,thigh=thigh)


def geometry(a,b,blue_a,blue_b):
    """No registration here. A new silhouette can't inherit the front lock."""
    def overlap(u,v):
        if not (u.any() and v.any()):
            raise ValueError("Check the original and new coverage")
        return round(float(iou(u,v)),4)
    return dict(overlap=overlap(a,b),pigment=overlap(blue_a,blue_b),
                contour90=outline_error(a,b)["p90Px"],width=a.shape[1])


def baseline():
    measured=inspect(job.ORIGINAL)
    points=chords()
    ref=measured[0]
    ref["gaps"]=gaps(measured[-1],points)
    if ref["gaps"]!=job.read(job.h3.HERE/"front-evidence.json")["separation"]["8448"]:
        raise ValueError("Changed source landmarks or units")
    spots=centres()
    if spots.sum()!=62:
        raise ValueError("Check the saved forehead selection")
    ref["spots"]=spot_contrast(measured[2],spots)
    return measured[:-1],points,spots


def measure(second,control):
    (ref,first,head,a,ink),points,spots=control
    out,eyes,face,b,blue,new=inspect(second)
    out["gaps"]=gaps(new,points)
    aligned=register(face,first,eyes)
    out["spots"]=spot_contrast(aligned,spots)
    return dict(original=ref,edit=out,shape=geometry(a,b,ink,blue),
                landmarks=landmarks(head,aligned,ref["ruler"]))


def earlier(control):
    """Same-seed prompt changes from the earlier colour-coverage study."""
    jobs=job.read(job.h3.HERE/"h3-turns.json")["files"]
    prior={}
    original=job.read(job.ORIGINAL/"receipt.json")
    for name in ("even48","fade48","inset48","compact48"):
        folder=job.ORIGINAL.parent/name
        if any(job.h3.digest(folder/f)!=jobs[name][f] for f in ("image.png","receipt.json","graph.json")):
            raise ValueError("Restore the prior "+name+" comparison")
        r=job.read(folder/"receipt.json")
        if (any(original[k]!=r[k] for k in ("seed","size","inputs","modelLock")) or
                original["study"]["sampler"]!=r["study"]["sampler"]):
            raise ValueError("Changed comparison conditions")
        prior[name]=measure(folder,control)
    return prior


def portrait_context():
    """Source appearance context only. The prior portrait stays local."""
    guide=job.BANK/"h3/portrait.png"
    if job.h3.digest(guide)!=job.h3.PORTRAIT:
        raise ValueError("Restore the prior portrait for this optional check")
    def samples(image,eyes,paper):
        x,y=eyes[1]-eyes[0]
        def place(a,b):
            return eyes.mean(0)+[x*a-y*b,y*a+x*b]
        result={}
        for name,centre in dict(forehead=place(0,-.7),left=place(-.52,.40),
                                right=place(.52,.40),wall=paper).items():
            u,v=np.rint(centre).astype(int)
            green=np.asarray(image.crop((u-32,v-27,u+32,v+27)))[:,:,1]
            result[name]=detail(green)
        return result
    with Image.open(guide) as guide_image, Image.open(job.ORIGINAL/"image.png") as original:
        # Manual pupil centres in the tilted portrait. The same probe as
        # before supplies open-eye centres on the unrotated camera.
        return dict(portrait=samples(guide_image,np.array([[416,517],[648,555]]),[95,220]),
                    front=samples(original,pupils(original,PROBE),[1376,608]))


def publish(cache,path,label,metrics,note,shape=None):
    """Direct immutable comparison only. Leave the viewer picks unchanged."""
    receipt=job.read(path/"receipt.json")
    png=cache.blob((path/"image.png").read_bytes(),"png")
    if png!=receipt["sha256"]+".png":
        raise ValueError("Check original source bytes")
    with Image.open(path/"image.png") as original:
        original.thumbnail((100,150),Image.Resampling.LANCZOS)
        thumb=bank.image(cache,np.asarray(original))
    f=dict(images={"colour":png},thumb=thumb,box=metrics["box"],size=receipt["size"],
           crop=[0,0,*receipt["size"]],job=receipt["variant"],study=receipt["study"],
           seconds=receipt["seconds"],source=receipt["sha256"],graph=receipt["graph"],
           guides=receipt["inputs"],light=metrics["light"],focusEyes=metrics["ruler"],note=note)
    if shape:
        f["matching"]=shape
    data=dict(name="orla",role=label.lower(),kind="body",h3Study=label,frames={"Front":f},
              views=["Front"],inputs=dict(seed=receipt["seed"],design=receipt["design"]),
              stats=metrics,finding=note)
    return cache.blob(bank.encode(data),"json").split(".")[0]


def pair(report,second,spec):
    cache=bank.Cache(bank.BANK,False)
    a=publish(cache,job.ORIGINAL,"Original",report["original"],
              "A is the exact front used for the hollow sculpt.")
    b=publish(cache,second,spec["label"],report["edit"],spec["note"],report["shape"])
    if (a,b)!=(ORIGINAL_VIEW,spec["view"]):
        raise ValueError("Check the saved comparison keys")
    links=views(a,b)
    if spec["worker"] is job:
        links["marked"]=links["cheek"]+"&on=b&mx=3035&my=880&note=The+new+lower+lid+line+ages+Orla.&cause=This+line+appears+only+in+the+retake."
    if spec["worker"] is subtle:
        links["neck"]+="&on=b&mx=2828&my=1558&note=Repeated+ridges+across+the+neck.&cause=Only+the+restrained+retake+shows+this+pattern."
    return links


def views(a,b):
    url=URL+"&a="+a+"&b="+b
    return dict(face=url+"&region=Face&native=1",brow=url+"&region=Face&native=1&y=-0.16&Y=-0.16",
                aligned=url+"&region=Face",figure=url+"&region=Fit",hands=url+"&region=Hand",
                neck=url+"&region=Face&native=1&y=0.61&Y=0.61",foot=url+"&region=Feet",
                other=url+"&region=Other+hand",blue=url+"&region=Torso",pigment=url+"&region=Waist",
                finger=url+"&region=Hand&native=1&x=0.05&X=0.05&y=0.12&Y=0.12",
                cheek=url+"&region=Cheek&native=1",mouth=url+"&region=Face&native=1&y=0.25&Y=0.25",
                thighs=url+"&region=Hips&native=1&y=0.17&Y=0.17")


def verify(second,variant):
    spec=RENDERS[variant]
    if job.h3.digest(second/"receipt.json")!=spec["receipt"]:
        raise ValueError("Restore the private retake receipt")
    spec["worker"].check(second)
    return spec


def replay(second,variant=job.NAME,control=None):
    """Rebuild only the reviewed pair. The receipt pins the graph and full PNG."""
    spec=verify(second,variant)
    report=measure(second,baseline() if control is None else control)
    if key(report)!=spec["measures"]:
        raise ValueError("Check retake measurements")
    links=pair(report,second,spec)
    atomic(job.HOME/(spec["prefix"]+"measurements.json"),bank.encode(report))
    atomic(job.HOME/(spec["prefix"]+"review.json"),bank.encode(links))
    return links


def series_data(rows):
    """Keep the original pixels and prompts. Pair scores only apply against Low."""
    frames={}
    for name,(ident,note) in rows.items():
        path=bank.REVIEW/(ident+".json")
        if job.h3.digest(path)!=ident:
            raise ValueError("Check prior source review")
        data=bank.read(path)
        f=data["frames"]["Front"]
        f.pop("matching",None)
        frames[name]=dict(f,note=note,neck=data["stats"]["neck"])
    return dict(name="orla",role="front photographs",kind="body",h3Study="Orla · Front photographs",
                frames=frames,views=list(frames),inputs={"seed":"12345 / 12346","design":job.h3.DESIGN},
                stats={},finding="Each edit starts from Low and its native face crop. Check the neck and hands as well as the eyes.")


def series():
    """Publish a direct comparison with independently selectable thumbnails."""
    control=baseline()
    for variant in RENDERS:
        replay(job.HOME/variant,variant,control)
    rows={
        "Low":(ORIGINAL_VIEW,"Low supplies the existing sculpt. The original forehead is smooth."),
        "Lines":(RENDERS[job.NAME]["view"],"Lines overstates the age. Check both eyelids and mouth corners."),
        "Soft":(RENDERS[subtle.NAME]["view"],"Soft improves the eyelids. Inspect the repeated ridges below the chin."),
    }
    cache=bank.Cache(bank.BANK,False)
    ident=cache.blob(bank.encode(series_data(rows)),"json").split(".")[0]
    if ident!="fbb94ed2822ad317d3447e6186611b3e475282d9642e5baf49fcdbb8b1860994":
        raise ValueError("Check source series")
    # Keep the three-photo comparison shared during review available on replay.
    rows["Plain"]=(RENDERS[plain.NAME]["view"],
                   "Plain removes the neck ridges. Check the darker cheeks, chin and under-chin shadow before changing the source.")
    ident=cache.blob(bank.encode(series_data(rows)),"json").split(".")[0]
    if ident!="db39817e33f758cf741f43f74739171d25c6c41efbfa91f3897fab56e1a901e5":
        raise ValueError("Check final source series")
    base=views(ident,ident)
    links={k:v+"&free=1&u=Low&v=Plain" for k,v in base.items()}
    links["expression"]=base["aligned"]+"&free=1&u=Lines&v=Soft"
    links["compare"]=base["neck"]+"&free=1&u=Soft&v=Plain"
    links["prompts"]=links["compare"]+"&prompts=1"
    links["cheeks"]=base["cheek"]+"&free=1&u=Soft&v=Plain"
    links["change"]=base["aligned"]+"&free=1&u=Soft&v=Plain"
    links["marked"]=(links["mouth"]+"&on=b&mx=2817&my=1267&note=Darker+mark+beside+the+chin+highlight."
                     "&cause=The+edit+changed+contrast.+Check+the+colour+before+assuming+relief.")
    atomic(job.HOME/"series.json",bank.encode(links))
    return links


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--control",action="store_true",help="Check the original against itself")
    mode.add_argument("--history",action="store_true",help="Replay four earlier same-seed edits")
    mode.add_argument("--portrait",action="store_true",help="Check the old local portrait for context")
    mode.add_argument("--subtle",action="store_true",help="Compare the restrained wording with Low")
    mode.add_argument("--plain",action="store_true",help="Compare the one-sentence deletion with Low")
    mode.add_argument("--series",action="store_true",help="Rebuild all pairs and a page with all fronts")
    args=cli.parse_args()
    if args.series:
        result=series()
    elif args.portrait:
        job.plan()
        result=portrait_context()
    elif args.control or args.history:
        job.plan()
        source=baseline()
        if args.control:
            result=measure(job.ORIGINAL,source)
            if (result["original"]!=result["edit"] or result["shape"]["overlap"]!=1 or
                    any(v["shift"]!=[0,0] for v in result["landmarks"].values())):
                raise ValueError("Failed the identical input check")
        else:
            result=earlier(source)
            if key(result)!=HISTORY:
                raise ValueError("Check prior measurements")
    else:
        name=plain.NAME if args.plain else subtle.NAME if args.subtle else job.NAME
        result=replay(job.HOME/name,name)
    print(json.dumps(result,indent=2))
