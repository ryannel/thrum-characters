"""Compare all four retired fronts with the signed sheet and two historical portraits.

Read only the archived review records. Matched samples are numerical diagnostics.
The viewer continues to display the original native pixels in both panels.
"""
import io
import json

import cv2
import numpy as np
from PIL import Image

from h3_realism_review import bank, job, key, contrast, atomic, URL, pupils, PROBE
from designs import approved

SIGNED="e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303"
ORIGINAL="3de4a0359e05634feeb7764101ce72e4dcff11004148e5e0b817c6d316f831c6"
CIARA="cf8c553178f5325d7050bc587848d1f06029c49db739c78d3497a173472dcc9f"
FRONTS="db39817e33f758cf741f43f74739171d25c6c41efbfa91f3897fab56e1a901e5"
CONCEPT="293a6dbd26e9acee47712eed70c190d83e76ea7c0e010e10c69b16a90d1ec047"
MEASURES="d26f2fc3c8dd8e65b6ab29dab13e7a86da92cf50fae9b23c22a5b03d1a0ba746"
VIEW="ead8aae6c61236dddf18272b86635f1fca5d4bbf0ed832e1697d6eb910e8124b"
SIGNED_VIEW="babea309a76efa1ecd3e667f002504f9f1ec23d7129cfde8cce8ee62d41fd636"
REGIONS={"nose":(0,.36),"chin":(0,1.455),"left":(-.53,.43),"right":(.53,.43),"forehead":(0,-.70)}
OFFSETS=(-6,0,6)
NOTES={
    "Low":"Low already loses most of the fine warm marks. This is the geometry control. Reject the face.",
    "Lines":"Reject Lines. Long lower-lid creases and forehead lines change the apparent age.",
    "Soft":"Reject Soft. The eyes and smile still look stiff, the cheek marks deepen and the neck has repeated ridges.",
    "Plain":"Reject Plain. Compare the bridge of the nose, both cheeks and chin. Most of the strong new marks land away from the bridge."
}


def record(ident):
    path=bank.REVIEW/(ident+".json")
    if job.h3.digest(path)!=ident:
        raise ValueError("Restore the private reference record")
    data=bank.read(path)
    for f in data["frames"].values():
        for blob in (f["images"]["colour"],f["thumb"]):
            if job.h3.digest(bank.REVIEW/blob)!=blob.split(".")[0]:
                raise ValueError("Restore the original review pixels")
    return data


def signed_panel():
    """Keep all four panels together. Never upsample the small face for scoring."""
    sheet=record(SIGNED)
    asset,raw=approved("orla")
    if (sheet["views"]!=["Front","L 45","Left","Rear"] or asset["layout"]!="four-view"
            or asset["sha256"]!=job.h3.DESIGN or sheet["inputs"]["files"]["colour"]!=asset["sha256"]):
        raise ValueError("Check signed four-panel design")
    with Image.open(io.BytesIO(raw)) as im:
        for frame in sheet["frames"].values():
            native=np.asarray(im.crop(frame["crop"]).convert("RGB"))
            with Image.open(bank.REVIEW/frame["images"]["colour"]) as src:
                if not np.array_equal(native,src):
                    raise ValueError("Replaced signed panel")
    return sheet["frames"]["Front"]["face"]


def measures_input():
    original,ciara,series=map(record,(ORIGINAL,CIARA,FRONTS))
    concept=bank.sources("orla","portrait")["colour"]
    guide=job.BANK/"h3/portrait.png"
    rows={}
    for label,info,path,code in (("Original",original,concept,CONCEPT),
                                 ("Ciara",ciara,guide,job.h3.PORTRAIT)):
        if job.h3.digest(path)!=code or info["inputs"]["files"]["colour"]!=code:
            raise ValueError("Restore the archived portrait")
        frame=info["frames"]["Front"]
        with Image.open(path) as a, Image.open(bank.REVIEW/frame["images"]["colour"]) as b:
            if a.mode!="RGB" or b.mode!="RGB" or not np.array_equal(a,b):
                raise ValueError("Different portrait pixels in viewer")
        if label=="Original":
            reference=frame["face"]
            mid=np.array(reference["eyes"])
            axis=np.array(reference["axis"])*reference["pupil"]
            eyes=np.array([mid-.5*axis,mid+.5*axis])
        else:
            # The same manually checked locations as the earlier portrait check.
            eyes=np.array([[416,517],[648,555]])
        rows[label]=(path,eyes)
    for label in series["views"]:
        frame=series["frames"][label]
        path=bank.REVIEW/frame["images"]["colour"]
        if frame["source"]!=path.stem:
            raise ValueError("Check capture lineage")
        # Re-measure native dark-component centres before rounding to viewer rulers.
        with Image.open(path) as im:
            eyes=pupils(im,PROBE)
        rows[label]=(path,eyes)
    return rows,series


def sample(im,eyes,at):
    """Use 200 samples per pupil spacing. Integrate 3 × 3 subpixels per cell."""
    eyes=np.asarray(eyes,dtype=float)
    if (eyes.shape!=(2,2) or not np.isfinite(eyes).all() or eyes[0,0]>=eyes[1,0] or
            not 200<=np.linalg.norm(eyes[1]-eyes[0])<=600):
        raise ValueError("Check the eye coordinates and sampling rate")
    x,y=eyes[1]-eyes[0]
    cx,cy=eyes.mean(0)
    # A 60 × 50 window with 14 extra pixels on every side for shifts and chords.
    v,u=np.meshgrid(np.arange(-39*3,39*3)+.5,np.arange(-44*3,44*3)+.5,indexing="ij")
    u=u/600+at[0]
    v=v/600+at[1]
    a,b=cx+x*u-y*v,cy+y*u+x*v
    l,t=int(np.floor(a.min()))-1,int(np.floor(b.min()))-1
    r,d=int(np.ceil(a.max()))+2,int(np.ceil(b.max()))+2
    if min(l,t)<0 or r>im.width or d>im.height or im.mode!="RGB":
        raise ValueError("Incomplete RGB window")
    data=np.asarray(im.crop((l,t,r,d)),dtype="float32")
    sampled=cv2.remap(data,(a-l).astype("float32"),(b-t).astype("float32"),cv2.INTER_LINEAR)
    return sampled.reshape(78,3,88,3,3).mean((1,3)).astype(float)


def marks(sample):
    """Count qualifying pixels, never anatomical spots. No shape interpretation."""
    if sample.shape!=(78,88,3) or not np.isfinite(sample).all():
        raise ValueError("Check the matched RGB samples")
    ring=contrast(sample.astype(float),6)
    g=ring[:,:,1]
    warm=g-ring[:,:,0]
    def window(a,x=0,y=0):
        return a[14+y:64+y,14+x:74+x]
    def share(a):
        return round(float(100*a.mean()),2)
    hit=(g>7)&(warm>1)
    shifted=[share(window(hit,x,y)) for x in OFFSETS for y in OFFSETS]
    return dict(percent=share(window(hit)),strict=share(window((g>10)&(warm>2))),
                shifted=[min(shifted),max(shifted)],
                green95=round(float(np.percentile(window(g),95)),2))


def measure(rows):
    results={}
    for name,(path,eyes) in rows.items():
        with Image.open(path) as im:
            areas={label:marks(sample(im,eyes,at)) for label,at in REGIONS.items()}
        results[name]=dict(source=job.h3.digest(path),eyes=eyes.round(4).tolist(),areas=areas)
    return dict(centres=REGIONS,spacing=200,shape=[60,50],offsets=OFFSETS,images=results)


def publish(series,report):
    if list(NOTES)!=series["views"] or set(report["images"])!={"Original","Ciara",*NOTES}:
        raise ValueError("Restore both portraits and the four fronts")
    def values(name):
        area=report["images"][name]["areas"]
        return f'{name} {area["nose"]["percent"]:.1f}%, {area["chin"]["percent"]:.1f}%'
    def note(name):
        return NOTES[name]+" Dark warm pixels on nose and chin · "+" · ".join(
            values(k) for k in ("Original","Ciara",name))
    data=dict(series,role="likeness check",h3Study="Orla · Likeness check",
              finding="The supplied Ciara portrait guided Low. Each edit saw only Low and its face crop.",
              stats=report,frames={k:dict(f,note=note(k)) for k,f in series["frames"].items()})
    return bank.Cache(bank.BANK,False).blob(bank.encode(data),"json").split(".")[0]


def signed_view(series,face):
    """The signed sheet is the only likeness guide. Keep history figures separate."""
    def frame(name,data):
        pixels=data["focusEyes"][2]
        note=(f'The signed face has {face["pupil"]:.2f} px between the pupils. '
              f'{name} has {pixels} px. Compare the eye shape, smile and jaw. '
              'The larger image invents fine pigment and has been rejected.')
        return dict(data,note=note)
    row=dict(series,role="retired fronts",h3Study="Orla · Signed face check",
             finding="The signed clothed four-view sheet alone defines likeness. "
                     "None of these earlier fronts was made from that sheet.",
             stats={"signed":SIGNED,"pupil":face["pupil"],"mouth":face["mouth"]},
             frames={k:frame(k,f) for k,f in series["frames"].items()})
    return bank.Cache(bank.BANK,False).blob(bank.encode(row),"json").split(".")[0]


def views(ident):
    out={}
    for name,source in (("signed",SIGNED),("original",ORIGINAL),("ciara",CIARA)):
        target=SIGNED_VIEW if source==SIGNED else ident
        base=URL+"&a="+source+"&b="+target+"&free=1&u=Front&region=Face"
        pairs={k.lower():base+"&v="+k for k in NOTES}
        url=pairs["plain"]+"&native=1"
        pairs.update(eyes=url,nose=url+"&y=0.075&Y=0.075",chin=url+"&y=0.34&Y=0.34",
                     cheek=url.replace("region=Face","region=Cheek"),
                     forehead=url+"&y=-0.16&Y=-0.16")
        if source==SIGNED:
            pairs.update(scale=url+"&Z=0.16626667",
                         marked=pairs["plain"]+"&on=a&mx=387&my=174&note=Signed+design+with+49.88+pixels+between+pupils."
                         "&cause=Fine+marks+in+the+retired+front+are+unverified.")
        out[name]=pairs
    return out


def replay():
    face=signed_panel()
    if face["pupil"]!=49.88 or face["mouth"]!=43.33:
        raise ValueError("Check the signed resolution ruler")
    rows,series=measures_input()
    if series["frames"]["Plain"]["focusEyes"][2]!=300:
        raise ValueError("Check Plain scale")
    if signed_view(series,face)!=SIGNED_VIEW:
        raise ValueError("Check signed-face comparison")
    report=measure(rows)
    if key(report)!=MEASURES:
        raise ValueError("Changed source measurements")
    ident=publish(series,report)
    if ident!=VIEW:
        raise ValueError("Changed likeness review")
    links=views(ident)
    atomic(job.HOME/"likeness-measurements.json",bank.encode(report))
    atomic(job.HOME/"likeness-review.json",bank.encode(links))
    return links


if __name__=="__main__":
    print(json.dumps(replay(),indent=2))
