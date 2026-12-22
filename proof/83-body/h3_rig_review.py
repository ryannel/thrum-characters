"""One new capture beside the signed sheet, with projection and lighting checks.

The original high-resolution RGB, diagram and signed sheet keep separate
hashes. The colour screen helps identify camera drift. It supplies no depth,
transparency or identity certificate.
"""
import argparse
from pathlib import Path
from urllib.parse import urlencode

import cv2
import numpy as np
from PIL import Image

import h3_rig_front as capture
import h3_realism_review as earlier
import h3_realism_portrait as portrait
from h3_publish import bank, URL
from h3_metrics import exposure
from h3_light import neck_shade
from h3_colour import pigment
from h3_outline import silhouette
from sculpt.store import atomic,encode

HOME=capture.HOME
SHOT=HOME/capture.NAME


def mask_check(image):
    small=np.asarray(image.resize((1364,2046),Image.Resampling.LANCZOS))
    blue=pigment(small)
    _,_,stats,_=cv2.connectedComponentsWithStats(blue.astype("uint8"))
    regions=sorted([[int(v) for v in row] for row in stats[1:] if row[4]>=250],
                   key=lambda row:-row[4])
    return small,regions


def foreground(image):
    rgb,areas=mask_check(image)
    mask=silhouette(rgb)
    y,x=np.nonzero(mask)
    box=np.rint(np.array([x.min(),y.min(),1+np.ptp(x),1+np.ptp(y)])*
                image.width/rgb.shape[1]).astype(int).tolist()
    return mask,areas,box


def preview(job=capture):
    shot=HOME/job.NAME
    r=job.check(shot)
    with Image.open(shot/"image.png") as original:
        small,regions=mask_check(original)
        print(r["sha256"],r["seconds"],"Blue islands at 1364 × 2046",regions[:8])
        # Review the face and the colour mask separately before publication.
        original.crop((2216,0,3416,1670)).save(shot/"head-check.png")
        print("Dark components in native eye band")
        rgb=np.asarray(original.crop((2200,430,3450,1400)))
        for threshold in (24,36,48):
            _,_,stats,mid=cv2.connectedComponentsWithStats((rgb.max(2)<threshold).astype("uint8"))
            good=(stats[:,4]>=45)&(stats[:,4]<900)&(stats[:,2:4].min(1)>=5)&(stats[:,2:4].max(1)<40)
            print(threshold,np.round(mid[good]+[2200,430],1)[:12].tolist())
        Image.fromarray(pigment(small).astype("uint8")*255).resize(
            (400,600),Image.Resampling.NEAREST).save(shot/"pigment-check.png")


def anatomy(mask):
    """Visible empty space and spans from this exposure in its own pixels."""
    y,x=np.nonzero(mask)
    top,bottom=y.min(),y.max()
    middle=mask.shape[1]//2
    def spans(t):
        iy=round(top+t*(bottom-top))
        runs=np.flatnonzero(np.diff(np.r_[False,mask[iy],False])).reshape(-1,2)
        return [[int(l),int(r)] for l,r in runs if r-l>=3]
    coords={str(t):spans(t) for t in (.20,.26,.29,.315,.35,.4,.45,.5,.56,.67,.82,.95)}
    pairs={}
    for t,parts in coords.items():
        inner=[r-l for l,r in parts if l<=middle<r]
        if len(inner)==1:
            pairs[t]=round(100.*float(inner[0]/(bottom-top+1)),2)
    joints=np.zeros((13,2))
    joints[[9,10],:]=[middle,round(top+.45*(bottom-top))]
    joints[[11,12],:]=[middle,round(top+.71*(bottom-top))]
    return dict(height=int(bottom-top+1),width=int(x.max()-x.min()+1),levels=coords,centralWidth=pairs,
                gap=earlier.thigh_gap(mask,joints))


def eyes_check(original,probe):
    """Record both pixels and normalized spread before looking at skin texture."""
    x,y,d=probe
    return dict(ruler=[x,y,d],light=exposure(original,probe),neck=neck_shade(original,probe),
                detail=earlier.native(original,probe))


def check_pose(original):
    """A comparison for pose drift only. Preserve both axes of the supplied diagram."""
    guide,_=capture.inputs()
    with Image.open(guide) as g:
        template=np.asarray(g)[:,:,0]<225
        rgb=np.asarray(original.resize(g.size,Image.Resampling.LANCZOS))
        mask=silhouette(rgb)
    shade=np.zeros_like(rgb)+23
    shade[mask&template]=[81,147,143]
    shade[mask&~template]=[255,135,47]
    shade[~mask&template]=[63,147,255]
    def bounds(m):
        ys,xs=np.where(m)
        return [int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]
    stats=dict(guide=bounds(template),observed=bounds(mask),width=1024,
               overlap=round(float((mask&template).sum()/(mask|template).sum()),5))
    return stats,shade


def publish(r,metrics,deviation,note,*,job=capture,label="Signed sheet + pose",context=None):
    cache=bank.Cache(bank.BANK,False)
    pixels=earlier.publish(cache,HOME/job.NAME,label,metrics,note)
    row=portrait.record(pixels)
    f=row["frames"]["Front"]
    if f["source"]!=r["sha256"] or f["guides"]!=job.INPUTS:
        raise ValueError("Check rig provenance")
    diagram,=[p for p in job.inputs() if p.name=="pose.png"]
    guide=cache.blob(diagram.read_bytes(),"png")
    if guide!=job.POSE+".png":
        raise ValueError("Incorrect pose path")
    f["images"].update(guide=guide,deviation=bank.image(cache,deviation))
    f.update(neck=metrics["neck"],poseTargets=metrics["targets"])
    meta=dict(signed=portrait.SIGNED,pose=job.POSE,shot=r["sha256"])
    if context is not None:
        meta["comparison"]=context
    row.update(role="rig-front",scanFront=meta)
    return cache.blob(bank.encode(row),"json").split(".")[0]


def views(candidate,d,span):
    def item(a,b,region,**kw):
        return URL+"&"+urlencode(dict(a=a,b=b,u="Front",v="Front",region=region,**kw))
    def compare(region,**kw):
        return item(portrait.SIGNED,candidate,region,**kw)
    def rig(region,l="guide",r="colour",**kw):
        return item(candidate,candidate,region,l=l,r=r,**kw)
    return dict(face=compare("Face"),body=compare("Fit"),one=compare("Face",native=1),
                scale=compare("Face",native=1,Z=round(d/span,8)),pose=rig("Fit"),
                delta=rig("Fit","colour","deviation"),right=rig("Hand"),
                left=rig("Other hand"),feet=rig("Feet"),light=rig("Face","colour","colour",native=1),
                prompt=rig("Fit",prompts=1),match=compare("Cheek"),neck=compare("Face",y=.55,Y=.55),
                earlier=item(earlier.ORIGINAL_VIEW,candidate,"Face"))


# This front has no visible pupils. The two closed-lid centres near
# (2658,852) and (2974,852) give approximate viewer and lighting windows
# only. Never pass them to the appearance/identity measurements.
IMAGE="5824c762c6eca590b1af85ab4aa756b880da16fe9a44710e994fd3b4db29025f"
NOTE=("Rejected. The stance follows the guide, but both eyes closed, the face changed and the "
      "guide's narrow waist carried over. The light is stronger from image left.")
PIN=Path(__file__).with_name("rig-evidence.json")


def green_panel():
    """Extent of green cotton, from the warm-hair top to the foot pixel.

    The material, stance and hair differ. Do not equate any of these spans
    to measured body widths. This proxy is specific to the signed outfit.
    """
    frame=portrait.record(portrait.SIGNED)["frames"]["Front"]
    with Image.open(bank.REVIEW/frame["images"]["colour"]) as source:
        r,g,b=np.asarray(source).astype(int).transpose(2,0,1)
    warm=(r-b>18)&(r-g>6)
    y=np.where(warm)[0]
    green=(g-r>6)&(b-r>0)
    widths={}
    for t in (.26,.29,.315,.35,.4):
        row=green[round(y.min()+np.ptp(y)*t)]
        if row.sum()<100:
            raise ValueError("Check signed panel and clothing")
        widths[str(t)]=round(float((np.ptp(np.flatnonzero(row))+1)*100/(np.ptp(y)+1)),2)
    return dict(top=int(y.min()),bottom=int(y.max()),greenWidth=widths)


def rig_windows(original):
    """Use projected joints as probes only where they actually hit fingers."""
    from h3_pose_review import study,targets
    xyz,tips=study.body(*study.POSES["open"])
    a=study.VIEWS["front"]
    c,*_=study.scene(xyz,a,682)
    q=c.project(tips.reshape(-1,3))[:,:2]
    m=silhouette(np.asarray(original.resize((682,1023),Image.Resampling.LANCZOS)))
    windows=targets(xyz,a,original.width)
    for k in ("Face","Cheek"):
        del windows[k]
    # The earlier chord routine uses midpoints of pairs of distal joints.
    # Here each projected last-bone midpoint already describes that sample.
    points=np.zeros((62,2))
    for k,i in [(21,0),(42,5)]:
        points[k:k+20]=np.repeat(q[i:i+5],4,axis=0)
    try:
        chords=earlier.finger_gaps(m,points)
    except ValueError:
        chords=None
    return dict(targets=windows,probes=anatomy(m),fingerChords=chords)


def run(check):
    r=capture.check(SHOT)
    if r["sha256"]!=IMAGE:
        raise ValueError("Review image and coverage again before publishing")
    signed=portrait.signed_panel()
    with Image.open(SHOT/"image.png") as original:
        mask,areas,box=foreground(original)
        if len(areas)!=3:
            raise ValueError("Recheck pigment")
        stats,deviation=check_pose(original)
        with Image.open(capture.inputs()[0]) as g:
            stats["guideWidth"]=anatomy(np.asarray(g)[:,:,0]<225)["centralWidth"]
        measurements=dict(box=box,signedSpan=signed["pupil"],pose=stats,
                          anatomy=anatomy(mask),blue=areas,green=green_panel(),
                          pupils=None,eyesOpen=False,approximate=True,
                          **rig_windows(original),**eyes_check(original,[2816,852,316]))
    ident=publish(r,measurements,deviation,NOTE)
    data=dict(view=ident,photo=r["sha256"],inputs=r["inputs"],graph=r["graph"],
              seconds=r["seconds"],metrics=measurements,approved=False,lock=False)
    links=views(ident,measurements["signedSpan"],measurements["ruler"][2])
    if check and encode(data)!=encode(bank.read(PIN)):
        raise ValueError("Different capture evaluation")
    atomic(HOME/"rig-evidence.json",encode(data))
    atomic(HOME/"rig-links.json",encode(links))
    print("Verified" if check else "Published",ident)
    print(links["face"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group()
    group.add_argument("--preview",action="store_true")
    group.add_argument("--check",action="store_true")
    args=cli.parse_args()
    if args.preview:
        preview()
    else:
        run(args.check)
