"""Sample native colour through a reloaded photographic fit. No new observations."""
import argparse
import cv2
import numpy as np
from PIL import Image

from h3_publish import bank, INDEX, ROOT, NAMES, checked, h3
from h3_surfaces import HOME, record
from h3_windows import patches
from h3_colour import exclude
from depth.camera import Camera
from raster import raster
from sculpt.surface import Surface

# Positions are fixed before inspecting the measured colour agreement.
# X in front-camera coordinates, Y measured downwards from the crown.
SITES={
    "Front":{"Forehead":(0.,.057),"Cheek":(.025,.092),"Clavicle":(.036,.194),
             "Upper arm":(.120,.268),"Forearm":(.184,.420),"Palm":(.239,.531),
             "Waist":(.036,.382),"Thigh":(.055,.633),"Shin":(.055,.815)},
    "Rear":{"Upper back":(.038,.222),"Lower back":(.035,.38),"Elbow":(.15,.359),
            "Rear thigh":(.061,.624),"Calf":(.055,.81)}
}
HEIGHT=1.71
REVIEW=HOME/"review"


class Native:
    """Hold only a single decoded pair. Rasterise small native windows on demand."""

    def __init__(self,row,files):
        self.row=row
        self.job=row["job"]
        self.name=row["name"]
        rec=checked(self.job,files[self.job])
        if (rec["study"]["source"] not in ("signed","direct") or
                NAMES[rec["study"]["view"]]!=self.name):
            raise ValueError("Expected the original photograph in this camera")
        self.sha=rec["sha256"]
        self.camera=Camera(**row["camera"])
        h,w=row["shape"]
        with Image.open(ROOT/self.job/"image.png") as original:
            if original.width*h!=original.height*w:
                raise ValueError("Check capture framing")
            self.scale=original.width/w
            self.rgb=np.asarray(original.convert("RGB"))
            thumbnail=np.asarray(original.convert("RGB").resize((w,h),Image.Resampling.LANCZOS))
        path=REVIEW/row["images"]["mask"]
        if h3.digest(path)!=path.stem:
            raise ValueError("Wrong saved silhouette")
        skin=(cv2.imread(str(path),0)>0)&~exclude(thumbnail)
        self.use=cv2.erode(skin.astype("uint8"),np.ones((7,7),"uint8"))

    def tile(self,mesh,site,source=False):
        camera=self.camera.resample(self.scale)
        anchor=np.array([site[0],.5-site[1],0])*HEIGHT
        xy=camera.project(anchor)[:2]
        r=256 if source else int(camera.scale*.25)+256
        origin=2*np.maximum(np.floor((xy-r)/2).astype(int),0)
        end=2*np.minimum(np.ceil((xy+r)/2).astype(int),np.array(self.rgb.shape[1::-1])//2)
        x,y=origin
        w,h=end-origin
        if min(w,h)<96:
            raise ValueError("Projection outside native frame")
        local=camera.resample(1.,origin)
        tri,_,z=raster(local.project(mesh.xyz),mesh.faces,w,h)
        rgb=self.rgb[y:y+h,x:x+w]
        # Nearest registered classification with subpixel centre convention.
        rows=np.floor((np.arange(y,y+h)+.5)/self.scale).astype(int)
        cols=np.floor((np.arange(x,x+w)+.5)/self.scale).astype(int)
        use=self.use[np.ix_(rows,cols)]>0
        use&=rgb[:,:,0].astype(int)>rgb[:,:,2].astype(int)+12
        return dict(angle=self.name,job=self.job,rgb=rgb,use=use,camera=local,
                    factor=np.ones(2),tri=tri,z=z,sha=self.sha,origin=origin)


def publish(key):
    book=bank.read(INDEX)
    cfg=book["windows"][key]
    name=cfg["fit"]
    out=book["exports"][name]
    if h3.digest(ROOT/(name+".zip"))!=out["archive"]:
        raise ValueError("Wrong archive")
    import zipfile
    import json
    with zipfile.ZipFile(ROOT/(name+".zip")) as z:
        build=json.loads(z.read("run.json"))["builds"][cfg["stage"]]
    return inspect(key,book,cfg,build,out["display"])


def ordered(key,build,pairs,title,display):
    """Keep held photographs distinct from fit photographs with the same requested angle."""
    book=bank.read(INDEX)
    if not key.startswith('orbit') or not key.isalnum():
        raise ValueError("Choose a named study")
    return inspect(key,book,dict(pairs=pairs,title=title),build,book["published"][display],ordered=True)


def inspect(key,book,cfg,build,display,*,ordered=False):
    data=record(REVIEW,build)
    path=REVIEW/data["glb"]
    if h3.digest(path)!=path.stem:
        raise ValueError("Restore the pinned mesh")
    mesh,_=Surface.reload(path)
    views={f["name"]:f for f in data["frames"]}
    if ordered:
        if not data.get("closure") or not data["diagnostic"]["audit"]["closed"]:
            raise ValueError("Choose a reloaded closed surface")
        source=bank.read(bank.REVIEW/(display+".json"))
        for name in {v for pair in cfg["pairs"] for v in pair}:
            row=views[name]
            angle=name.partition(" · ")[2] if name.startswith("Check ") else name
            ref=source["frames"][angle]
            if (ref["job"]!=row["job"] or ref["source"]!=book["files"][row["job"]]["image.png"]
                    or (name.startswith("Check ") and row["used"])):
                raise ValueError("Incorrect comparison photograph")
            views[name]=dict(row,name=angle)
    frames,capacity,missing={},{},{}
    cache=bank.Cache(bank.BANK,False)
    for start,end in cfg["pairs"]:
        a,b=[Native(views[v],book["files"]) for v in (start,end)]
        note="64 × 64 native pixels on the reloaded photographic fit. "
        note+=("The other camera also supplied geometry." if views[end]["used"] else "The other camera was withheld.")
        for site,(x,y) in SITES[start].items():
            if site in capacity:
                raise ValueError("Repeated region")
            side=1 if views[end]["angle"][0]>0 else -1
            p=(side*x,y)
            first=a.tile(mesh,p,True)
            second=b.tile(mesh,p)
            (_,f,width),=patches(first,second,mesh,{site:p},cache,note=note)
            capacity[site]=width
            if not f:
                missing[site]="No clear 64 px square"
            else:
                m=f["sample"]
                m["pixels"]=[(xy+v["origin"]).tolist() for xy,v in zip(m["pixels"],(first,second),strict=True)]
                m["used"]=[views[v]["used"] for v in (start,end)]
                m["fit"]=build
                m["display"]=display
                # The nearest clear window may be on a different feature,
                # especially at sheet resolution. Never count that as skin
                # from the proposed site, or count one patch twice.
                prior=[v["sample"] for v in frames.values() if v["sample"]["jobs"][0]==a.job]
                if m["distance"]>max(32,.015*a.camera.scale*a.scale*HEIGHT):
                    missing[site]="Nearest visible sample too far from site"
                elif any(max(abs(np.subtract(m["pixels"][0],p["pixels"][0])))<64 for p in prior):
                    missing[site]="Overlaps another sample"
                else:
                    frames[site]=f
                    print(site,m["projected"]["fixed"],m.get("returned",{}).get("fixed",{}).get("fine"),flush=True)
            del first,second
        del a,b
    if not frames:
        raise ValueError("No matching windows")
    role="h3-"+key
    row=dict(name="orla",role=role,kind="detail",h3Study=cfg["title"],h3Detail=True,
             views=list(frames),frames=frames,stats={},inputs=dict(mesh=path.stem,build=build),
             capacity=capacity,missing=missing,finding="A matching projection is necessary but does not establish that the same skin feature survived. Camera and shape errors, lighting and invented marks all affect agreement.")
    ident=cache.blob(bank.encode(row),"json").split(".")[0]
    with bank.updating(bank.REVIEW/"catalog.json") as catalog:
        catalog["orla"][role]=dict(title="H3 · "+cfg["title"],key=ident,views=list(frames),kind="detail")
    print(key,ident)
    return ident


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sets",nargs="*")
    args=cli.parse_args()
    for key in args.sets or bank.read(INDEX)["windows"]:
        publish(key)
