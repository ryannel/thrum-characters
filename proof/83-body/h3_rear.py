"""Compare candidate colour around the four rear markings on original RGB samples."""
import cv2
import numpy as np
from PIL import Image

from h3_colour import pigment
from h3_publish import bank, INDEX, ROOT, h3
from h3_profile import ALL_BACK
from h3_surfaces import record


def connected(mask, anchor):
    """Keep only the component carrying the largest part of the central mark."""
    _,labels=cv2.connectedComponents(mask.astype("uint8"))
    counts=np.bincount(labels[anchor & mask].ravel())
    if len(counts)<2 or counts.max()<.5*anchor.sum():
        raise ValueError("Check ambiguous, missing or disconnected pigment")
    return labels==counts.argmax()


def measure(rgb, height, region, split):
    """Colour screening only. No assumption about opacity, roughness or relief."""
    x,y,w,h=region
    r=round(.015*height)+2
    if min(x,y,rgb.shape[1]-x-w,rgb.shape[0]-y-h)<r or not y<split<y+h:
        raise ValueError("Need surrounding pixels on every side of the window")
    block=np.s_[y:y+h,x:x+w]
    top=np.s_[y:split,x:x+w]
    red,green,blue=np.moveaxis(rgb.astype("int16"),-1,0)
    normal=pigment(rgb)
    centre=np.zeros_like(normal)
    centre[block]=True
    core=connected(normal,centre & normal)
    strong=connected(core & (blue-red>90),core)
    soft=connected((blue>red) & (blue>green),core)
    if (soft & ~centre).any():
        raise ValueError("Mark reaches the sampling window boundary")

    # Apply the same warm-pixel test as h3_sources, before cropping. Do not
    # count a finger, background gap or neighbouring rejected pixels as skin.
    warm=(red-blue>18)&(red-green>4)
    distance=cv2.distanceTransform(warm.astype("uint8"),cv2.DIST_L2,5)
    def share(m,area=block):
        return round(float(m[area].mean()),6)
    clear={str(n):share(distance>height*n/1000) for n in (0,5,10,15)}
    safe=distance>.01*height
    # Native width of the top fade on parallel central scanlines.
    columns=np.flatnonzero(strong.any(0))
    mid=int(np.median(columns))
    cols=np.arange(mid-round(.01*height),mid+round(.01*height)+1)
    if not strong[:,cols].any(0).all():
        raise ValueError("Check central scanlines")
    fade=strong[:,cols].argmax(0)-soft[:,cols].argmax(0)
    # Cyan shows low chroma at the boundary, amber the extra distance screen.
    view=np.full((*core.shape,3),[82,86,100],dtype="uint8")
    view[soft]=[95,198,242]
    view[core]=[55,106,210]
    view[strong]=[32,68,146]
    view[warm]=[238,166,59]
    view[safe]=[44,197,158]
    stats=dict(pixels=w*h,strong=share(strong),regular=share(core),soft=share(soft),
               clear=clear,upper=share(safe,top),fade=int(np.median(fade)),radius=round(.01*height,2))
    return stats,view[block]


def native(im, frame):
    # Inner 80% of silhouette width at the hips. The upper subset ends before
    # the leg gap. Framing and normalisation are independent of pigment.
    x,y,w,h=frame["box"]
    centre=x+w/2
    hip=frame["posterior"]["hip"]*im.height/2046
    left,right=round(centre-.4*hip),round(centre+.4*hip)
    a,b=round(y+.38*h),round(y+.55*h)
    margin=round(.02*h)
    rect=(left-margin,a-margin,right+margin,b+margin)
    if min(rect[:2])<0 or rect[2]>im.width or rect[3]>im.height:
        raise ValueError("Clipped source")
    region=(margin,margin,right-left,b-a)
    m,visual=measure(np.asarray(im.crop(rect).convert("RGB")),h,region,margin+round(y+.5*h)-a)
    return m,visual,[left,a,right-left,b-a]


def publish():
    book=bank.read(INDEX)
    base=book["published"]["singleRear"]
    data=record(bank.REVIEW,base)
    if data["role"]!="h3-singleRear" or data["views"]!=list(ALL_BACK.values()):
        raise ValueError("Check the matched rear study")
    cache=bank.Cache(bank.BANK,False)
    for job,label in ALL_BACK.items():
        f=data["frames"][label]
        path=ROOT/job/"image.png"
        if (f["job"]!=job or f["source"]!=book["files"][job]["image.png"]
                or h3.digest(path)!=f["source"] or f.get("maps")):
            raise ValueError("Check pinned original "+job)
        with Image.open(path) as im:
            if list(im.size)!=f["size"]:
                raise ValueError("Different source grid")
            m,image,box=native(im,f)
        words=f["study"]["prompt"].lower().split()
        m.update(words=len(words),seat=sum(w.strip(".,")=="seat" for w in words))
        f["images"]["textureMargin"]=bank.image(cache,image)
        f["placement"]={"textureMargin":box}
        f["rearRead"]=m
        print(label,m)
    title="Orla · Rear colour available for texture"
    role="h3-rearAudit"
    data.update(role=role,h3Study=title,sourceReport=base,
                finding="Compare the same fraction of each hip view. The skin test excludes blue, pale transitions and a safety margin. These are colour candidates in a 2D window.")
    key=cache.blob(bank.encode(data),"json").split(".")[0]
    with bank.updating(bank.REVIEW/"catalog.json") as catalog:
        catalog["orla"][role]=dict(key=key,title="H3 · "+title,views=data["views"],kind="body")
    print("rearAudit",key)


if __name__=="__main__":
    publish()
