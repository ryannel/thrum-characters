"""Publish two small, separate reviews of resolution and colour on Orla's fixed front."""
import argparse
import numpy as np
from h3_front_observe import (front, HERE, RUN, read, encode, atomic, digest)
from h3_phase_maps import make, full, window_z, bank, attach, resize
from h3_colour_audit import PIN as COLOUR, CANDIDATE
import h3_response_audit as measured
from h3_response_audit import job

PIN=HERE/"front-response-maps.json"


def window(cache,photo,part,k,data):
    if k=="tight":
        box=job.detail(job.BOXES[part])
        row=data["detail"]["candidates"]["tight"]
        score=data["detail"]["depth"]
    else:
        box=job.BOXES[part]
        row=data["candidates"][k]
        score=data["depth"][k]
    z=window_z(part) if k=="div1" else np.pad(measured.crop_range(part,k),((0,0),(0,3)),mode="edge")
    n=measured.array(part,k)
    a,b,c,d=box
    scale=photo.view.camera.scale*full.SHAPE[1]/len(photo.view.z)*len(z)/(d-b)
    mask=full.sample(photo.view.foreground.astype("f"),box,z.shape,full.SHAPE)>.5
    mask[:,-3:]=False
    images=make(cache,z,n,score["fit"]["fit"][0],scale,mask)
    ctx=row["context"]
    detail={"Crop in the photo":f"{c-a:,} × {d-b:,}",
            "Normals vs wider crop":f'{ctx["pre"]["median"]:.2f}°',
            "With tilt aligned":f'{ctx["post"]["median"]:.2f}°',
            "Direction change":str(ctx["chords"]["2"]["cosine"]),
            "Triangle vs normal":f'{score["slope"]["triangle"]["median"]:.2f}°'}
    return dict(images=images,detail=detail,box=[a,b,c-a,d-b],width=z.shape[1],height=len(z))


def sampling(cache,photo,rows):
    data={}
    for k,label,short,note in (
        ("div8","Reduced","⅛ per side","Cut from a single frame, reduce each dimension to one eighth, then present the same crop to the estimator."),
        ("div1","Native","Full crop","Use the original colour samples, with the same crop and model grid as Reduced."),
        ("tight","Tighter","1∶1 crop","The same number of model samples with less context. Check where the lid, lip corners and palm lines move.")):
        regions={name:window(cache,photo,name,k,rows[name]) for name in job.PARTS}
        data[k]=dict(label=label,short=short,note=note,windows=regions)
    return dict(order=list(data),items=data,source=job.PHOTO,size=list(full.SHAPE),
        explanation="Choose the head or either hand. Each prediction uses a 768 × 1,024 grid. Slopes join adjacent samples from the four-pass range. The wider crop supplies a separate check on the same photo. Compare the tighter crop on its own smaller area. Depth contrast varies by window.")


def chroma(cache,photo,checks):
    data={}
    for k,label,short,note in (
        ("base","Unchanged","Original RGB","One unaltered exposure. Compare slopes and normals at the abdomen."),
        ("hard","Hard edge","Extra spot","Colour control only. The extra marker has a sharp edge and no physical thickness."),
        ("fade","Soft edge","Extra spot","Same centre, colour and outside radius. Ramp inward across half the radius."),
        ("tint","Hue shift","Existing blue","No extra spot. Change only the blue colour at constant linear luminance.")):
        z=measured.frame(k)[:,:,2]
        n=measured.directions(k)
        stats=checks["base"] if k=="base" else checks["tests"][k]["fit"]
        scale=photo.view.camera.scale*len(z)/len(photo.view.z)
        mask=resize(photo.view.foreground,z.shape)
        images=make(cache,z,n,stats["fit"][0],scale,mask)
        detail={"Depth passes":"Four","Normal passes":"One","Grid":"682 × 1,024"}
        if k!="base":
            areas={"Spot centre":"centre","Spot edge":"edge"} if k!="tint" else {
                "Upper left edge":"leftEdge","Upper right edge":"rightEdge","Lower edge":"lowerEdge"}
            areas["Distant check"]="distant"
            for name,band in areas.items():
                a=checks["tests"][k]["patches"][band]
                detail[name+" · normals"]=f'{a["degrees"]["median"]:.2f}°'
                detail[name+" · depth"]=f'{a["depth"]["medianMm"]:.2f} mm'
                detail[name+" · fitted"]=f'{a["integrated"]["medianMm"]:.2f} mm'
        data[k]=dict(label=label,short=short,note=note,images=images,width=z.shape[1],height=len(z),
                     detail=detail)
    return dict(order=list(data),items=data,source=job.PHOTO,size=list(full.SHAPE),
        explanation="Photo always shows the original. The spot exists only in the sensor input at (312, 373), radius 24. Slopes join adjacent depth samples. Depth contrast varies by field. Values are median absolute changes against Unchanged. Fitted uses the same range and normal solve for every test.")


def report():
    job.check(measured.BANK)
    job.verify_boxes()
    a,b=read(measured.PIN),read(COLOUR)
    c=read(CANDIDATE)["review"]
    if (a["source"]!=job.PHOTO or b["source"]!=job.PHOTO or b["control"]!=digest(CANDIDATE)
            or a["receipt"]!=b["receipt"] or a["receipt"]!=digest(measured.BANK/"report.json")):
        raise ValueError("Check published inputs")
    p=front()
    cache=bank.Cache(bank.BANK,False)
    return dict(schema=1,measurement=digest(measured.PIN),colour=digest(COLOUR),
                resolution=attach(c,sampling(cache,p,a["windows"])),
                pigment=attach(c,chroma(cache,p,b["probes"])))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=report()
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Changed sampling or pigment maps")
        print("Verified",PIN)
    else:
        atomic(RUN/PIN.name,encode(evidence))
    print(evidence)
