"""Audit visible skin colour and contrast at the signed design's sampling rate.

Never alter a photograph or infer a count of freckles. All windows use
the same sensor pitch, before reading any diagnostic. No learned model.
"""
import argparse
import hashlib
from pathlib import Path
from urllib.parse import urlencode

import cv2
import numpy as np
from PIL import Image

from h3_framed_review import EXPOSURES, pin, TAKES
from h3_rig_review import HOME, bank, portrait, atomic, encode, URL

PIN=Path(__file__).with_name("face-colour.json")
POINTS={"forehead":(0,-34),"nose":(0,16),"left":(-28,21),"right":(28,21)}


def grid(im,eyes):
    # All comparisons are of level fronts. Round the signed eye span to
    # 50 and leave its original pixels unchanged. Pool the finer images.
    x,y,d=map(float,eyes)
    if im.mode!="RGB" or not 49.5<=d<500 or not np.isfinite(eyes).all():
        raise ValueError("Check signed sampling rate")
    if d<50.5:
        d=50.0
    box=[round((x if n%2==0 else y)+i*d/50) for n,i in enumerate((-56,-50,56,82))]
    l,t,r,b=box
    if not (0<=l<r<=im.width and 0<=t<b<=im.height and r-l>=112 and b-t>=132):
        raise ValueError("Check signed windows")
    pixels=np.asarray(im.crop(box),np.float32)
    return cv2.resize(pixels,(112,132),interpolation=cv2.INTER_AREA),box


def probe(pixels):
    if pixels.shape!=(132,112,3) or not np.isfinite(pixels).all() or pixels.min()<0 or pixels.max()>255:
        raise ValueError("Check RGB measurement window")
    red=cv2.cvtColor(pixels.astype(np.float32)/255,cv2.COLOR_RGB2LAB)[:,:,1]
    g=pixels[:,:,1].astype(np.float64)
    contrast=sum(np.roll(g,(u,v),(0,1)) for u,v in ((0,-2),(0,2),(-2,0),(2,0)))/4-g

    def read(dx,dy):
        a,c={},{}
        for key,(x,y) in POINTS.items():
            window=np.s_[44+y+dy:57+y+dy,49+x+dx:64+x+dx]
            a[key]=float(np.median(red[window]))
            c[key]=float(np.percentile(contrast[window],95))
        return dict(nose=a["nose"]-a["forehead"],
                    cheeks=(a["left"]+a["right"])/2-a["forehead"],
                    left=c["left"],right=c["right"],forehead=c["forehead"])

    checks=[read(i,j) for i in (-2,0,2) for j in (-2,0,2)]
    return dict(values={k:round(v,2) for k,v in checks[4].items()},
                shifts={k:[round(f(test[k] for test in checks),2) for f in (min,max)] for k in checks[4]})


def measure(im,eyes):
    rgb,(l,t,r,b)=grid(im,eyes)
    dx,dy=(r-l)/112,(b-t)/132
    boxes=[[round(l+(x+49)*dx,4),round(t+(y+44)*dy,4),round(15*dx,4),round(13*dy,4)]
           for x,y in POINTS.values()]
    return dict(boxes=boxes,**probe(rgb))


def item(ident,title,eyes,digest=None):
    row=portrait.record(ident)
    f=row["frames"]["Front"]
    if digest and (row["scanFront"]["shot"]!=digest or f["source"]!=digest or
                   row["scanFront"]["signed"]!=portrait.SIGNED or
                   row["stats"]["approximate"] or not row["stats"]["eyesOpen"]):
        raise ValueError("Only verified open-eyed signed fronts")
    with Image.open(bank.REVIEW/f["images"]["colour"]) as im:
        stats=measure(im,eyes)
    return dict(label=title,source=f["images"]["colour"],**stats)


def inspect(cache):
    signed=portrait.signed_panel()
    rows={portrait.SIGNED:item(portrait.SIGNED,"Approved sheet",[*signed["eyes"],signed["pupil"]])}
    for key,(digest,_,title,_,_) in EXPOSURES.items():
        data=bank.read(pin(key))
        job=TAKES[key]
        frame=portrait.record(data["view"])["frames"]["Front"]
        if (frame["study"]!=job.specification() or frame["guides"]!=job.INPUTS or
                data["inputs"]!=job.INPUTS or frame["graph"]!=data["graph"]):
            raise ValueError("Check submitted input order and graph")
        for path in job.inputs():
            if cache.blob(path.read_bytes(),"png")!=job.INPUTS[path.name]+".png":
                raise ValueError("Changed original picture")
        pupils=np.array(data["metrics"]["pupils"])
        if pupils.shape!=(2,2) or abs(pupils[0,1]-pupils[1,1])>4 or pupils[1,0]<=pupils[0,0]:
            raise ValueError("Check level front")
        eyes=[*pupils.mean(0),np.linalg.norm(pupils[1]-pupils[0])]
        rows[data["view"]]=item(data["view"],title,eyes,digest)
    return dict(signed=portrait.SIGNED,order=list(rows),samples=rows)


def run(check):
    cache=bank.Cache(bank.BANK,False)
    data=inspect(cache)
    # Recreate earlier shared links when a newer exposure joins the list.
    reports={}
    for n,key in enumerate(EXPOSURES,2):
        order=data["order"][:n]
        report=dict(data,order=order,samples={i:data["samples"][i] for i in order})
        ident=cache.blob(bank.encode(report),"json").split(".")[0]
        reports[key]=ident
    data["history"]=reports
    evidence=dict(report=ident,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),**data)
    if check and evidence!=bank.read(PIN):
        raise ValueError("Different colour comparison")
    atomic(HOME/PIN.name,encode(evidence))
    links={}
    signed=data["signed"]
    for i,k in enumerate(data["order"][1:],1):
        a=data["order"][i-1]
        job=list(EXPOSURES)[i-1]
        for suffix,extra in (("face",{}),("boxes",dict(areas=1)),("pair",dict(a=a)),
                             ("prompt",dict(prompts=1)),("prompts",dict(a=a,prompts=1)),
                             ("skin",dict(region="Cheek"))):
            p=dict(a=signed,b=k,u="Front",v="Front",region="Face",faces=ident)
            p.update(extra)
            links[job+suffix]=URL+"&"+urlencode(p)
        print(job,links[job+"face"])
    atomic(HOME/"face-colour-links.json",encode(links))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    run(cli.parse_args().check)
