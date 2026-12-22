"""Inspect a proposed head sheet without replacing the approved character."""
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from PIL import Image

import bank
import character_sheet as sheet
import measure
from ledger import price


def panel(cache,im,index):
    crop=bank.cell(im,index,(4,1))
    frame=im.crop(crop).convert("RGB")
    pixels=np.asarray(frame)
    thumb=frame.copy()
    thumb.thumbnail((150,150),Image.Resampling.LANCZOS)
    row=dict(images=dict(colour=bank.image(cache,pixels)),thumb=bank.image(cache,np.asarray(thumb)),
             crop=crop,box=[0,0,*frame.size])
    if index==0:
        face=measure.detect(pixels)
        if not face or face["pupil"]<.08*frame.width:
            raise ValueError("Check front face and hair framing")
        row["face"]=face
    return row


def review(folder,data,portrait):
    cache=bank.Cache(bank.BANK,False)
    name=data["subject"]
    record=bank.read(folder/"outcome.json")
    path=folder/"image.png"
    if (bank.read(folder/"submission.json")!=data or record["status"]!="received"
            or record["outputs"]!=1 or record["model"]!=data["model"]
            or bank.filehash(path)!=record["sha256"] or bank.digest(portrait)!=data["input"]):
        raise ValueError("Check original portrait, shot and receipt")
    refs=bank.read(bank.REVIEW/"catalog.json")[name]
    ids=[refs[k]["key"] for k in ("portrait","signed-design")]
    baseline=[bank.read(bank.REVIEW/(k+".json")) for k in ids]
    if (baseline[1]["inputs"]["files"]["colour"]!=data["signed"]
            or bank.filehash(bank.sources(name,"portrait")["colour"])!=data["input"]):
        raise ValueError("Wrong concept or signed reference")
    with Image.open(path) as im:
        if list(im.size)!=record["size"] or im.width<4*1200:
            raise ValueError("Check sheet resolution")
        frames={k:panel(cache,im,i) for i,k in enumerate(sheet.VIEWS)}
        size=im.size
    source,design=[r["frames"]["Front"]["face"] for r in baseline]
    face=frames["Front"]["face"]
    stats=dict(pixels=[r["pupil"] for r in (source,design,face)],
               mouth=[round(r["mouth"]/r["pupil"],4) for r in (source,design,face)],
               deviation=[measure.distance(f,face) for f in (source,design)])
    proposal=dict(name=name,role=data["role"]+"-"+data["attempt"],kind="face",
                  views=sheet.VIEWS,frames=frames,size=size,stats=stats,
                  inputs=dict(files=dict(colour=record["sha256"]),parent=data["input"],model=record["model"],
                              seed=data["seed"],signed=data["signed"]),
                  faceSheet=dict(original=ids[0],signed=ids[1],approved=False,prompt=data["prompt"],
                                 originalFile=cache.blob(portrait,"png"),sheet=cache.blob(path.read_bytes(),"png")))
    key=Path(cache.blob(bank.encode(proposal),"json")).stem
    def link(a=ids[0],b=key,region="Face",u="Front",v="Front",**extra):
        return "http://127.0.0.1:5204/references/?"+urlencode(dict(person=name,a=a,b=b,u=u,v=v,
                                                                    region=region,**extra))
    urls=dict(portrait=link(),signed=link(ids[1]),cheek=link(region="Cheek"),
              native=link(native=1),profile=link(key,v="Left",free=1,region="Fit"),
              oblique=link(key,v="L 45",free=1,region="Fit"),rear=link(key,u="Left",v="Rear",free=1,region="Fit"),
              request=link(prompts=1))
    evidence=dict(report=key,photo=record["sha256"],input=data["input"],design=data["signed"],
                  status="proposal",seconds=record["seconds"],usd=round(price(record["usage"]),6),
                  stats=stats,panels={k:f["images"]["colour"] for k,f in frames.items()})
    bank.atomic(folder/"review.json",bank.encode(evidence))
    bank.atomic(folder/"links.json",bank.encode(urls))
    print(stats)
    print(urls["portrait"])
    return evidence
