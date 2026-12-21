"""Visible profile and coverage comparisons. All distances are image measurements."""
import numpy as np
import cv2
from h3_colour import pigment
from h3_publish import bank, ROOT
from h3_metrics import masks, boundary, subject_range, unit


BACK={"capture48_rear":"Original","capture48_rear2":"Anatomy","capture48_rear3":"Positive"}
ALL_BACK={**BACK,"capture48_rear4":"Single"}


def top_boundary(ink):
    """Top of the main lower patch, away from side and leg boundaries.

    Fixed, reproducible screen. Do not select samples based on their depth
    or normals. Fail empty for a missing or too narrow continuous arc.
    """
    h,w=ink.shape
    y,x=np.indices((h,w))
    count,pieces,boxes,_=cv2.connectedComponentsWithStats(
        (ink&(y>.525*h)).astype("uint8"))
    if count<2:
        return np.zeros_like(ink)
    k=1+boxes[1:,4].argmax()
    left,top,width,height,_=boxes[k]
    keep=(pieces==k)
    arc=keep.argmax(0)
    return (keep & (y<=arc[None,:]+2) & (y<=top+height*.31)
            & (x>=left+.14*width) & (x<=left+.86*width))


def upper_arc(job,cache=None,frame=None):
    """Use exactly the colours seen by the crop predictor."""
    from PIL import Image
    folder=ROOT/job
    region=bank.read(folder/"fields.json")["regions"]["_crop"]
    with Image.open(folder/"image.png") as original:
        im=original.crop(tuple(region["box"])).resize(tuple(region["input"]),Image.Resampling.LANCZOS)
        rgb=np.asarray(im.resize(tuple(region["size"])))
    ink=pigment(rgb)
    arc=top_boundary(ink)
    if not arc.any():
        return None
    with np.load(folder/"fields.npz",allow_pickle=False) as data:
        n=unit(data["normal_crop"])
        z=data["pointmap_crop"][:,:,2]
        body=subject_range(rgb,z,n)
    samples=[]
    result=boundary(n,z,ink,body,"Lower · top only",arc,samples=samples)
    if result and cache is not None:
        y,x,i,j=samples[0]
        # Preserve the individual samples at grid resolution. Reference
        # strips straddle the central four-pixel chords at +/- eight pixels.
        overlay=(rgb*.68).astype("uint8")
        overlay[i[[0,1,4,5]],j[[0,1,4,5]]]=[255,183,75]
        overlay[y,x]=[55,255,202]
        frame["images"]["arcSamples"]=bank.image(cache,overlay)
        frame["placement"]["arcSamples"]=frame["placement"]["nearNormal"]
    return result


def upper_rear_edge(job):
    """Measure the upper arc separately from the lower contact and occlusion boundaries."""
    from PIL import Image
    if job not in ALL_BACK:
        raise ValueError("Check rear camera")
    folder=ROOT/job
    region=bank.read(folder/"fields.json")["regions"]["_crop"]
    with Image.open(folder/"image.png") as original:
        im=original.crop(tuple(region["box"])).resize(tuple(region["input"]),Image.Resampling.LANCZOS)
        rgb=np.asarray(im.resize(tuple(region["size"])))
    ink=pigment(rgb)
    h,w=ink.shape
    yy,xx=np.indices((h,w))
    line=int(.525*h)
    top=ink[line:].argmax(0)+line
    arc=(np.abs(xx-w/2)<.1*w)&(np.abs(yy-top[None,:])<=3)&(yy>line)
    with np.load(folder/"fields.npz",allow_pickle=False) as data:
        n=unit(data["normal_crop"])
        z=data["pointmap_crop"][:,:,2]
        body=subject_range(rgb,z,n)
    return boundary(n,z,ink,body,"Rear · top only",arc)


def posterior(rgb):
    """Normalise a matched rear colour patch by body height and by hip width."""
    body,ink=masks(rgb)
    ys=np.nonzero(body)[0]
    crown=ys.min()
    height=np.ptp(ys)+1
    ratio=(np.arange(len(body))-crown)/height
    middle=(ratio>.365)&(ratio<.58)
    _,labels,boxes,_=cv2.connectedComponentsWithStats((ink&middle[:,None]).astype("uint8"))
    if len(boxes)<2:
        raise ValueError("Check central rear coverage manually")
    core=labels==(1+boxes[1:,4].argmax())
    counts=core.sum(1)
    rows=np.flatnonzero(counts>.0015*height)
    if not len(rows):
        raise ValueError("Insufficient pigment")
    # Include the central connected component of the silhouette only, excluding hands.
    mid=body.shape[1]//2
    def span(line):
        if not line[mid]:
            raise ValueError("Expected centred rear subject")
        lo=np.flatnonzero(~line[:mid])
        hi=np.flatnonzero(~line[mid:])
        if not len(lo) or not len(hi):
            raise ValueError("Clipped hip")
        return int(mid+hi[0]-lo[-1]-1)
    hip=max(span(line) for line in body[(ratio>.43)&(ratio<.5)])
    top=rows[0]
    width=counts[top:top+max(1,round(.2*(rows[-1]-top+1)))].max()
    return dict(height=int(height),hip=int(hip),top=round(float(ratio[top]),5),
                upper=round(float(width/hip),5),width=round(float(counts.max()/hip),5),
                area=round(float(core.sum()/height**2),7))


def projection(body,reference):
    """Image-left contour relative to the same registered reference in each stage."""
    ys=np.nonzero(reference)[0]
    height=int(np.ptp(ys)+1)
    if body.shape!=reference.shape or height<100:
        raise ValueError("Check profile registration")
    y=(np.arange(len(body))-ys.min())/height
    chest=(y>.225)&(y<.298)
    abdomen=(y>.319)&(y<.37)
    if not body[chest|abdomen].any(axis=1).all():
        return None
    margin=body.argmax(1)
    leading=float(np.percentile(margin[chest],10))
    middle=float(np.median(margin[abdomen]))
    return dict(projection=round((middle-leading)/height,5),
                chest=round(leading,1),abdomen=round(middle,1))


def dimensions(rgb,view):
    """Compare two profiles after orienting their measurement axes towards image left."""
    if view not in ("left","right","rear"):
        raise ValueError("Require a cardinal back or side view")
    if view=="right":
        rgb=rgb[:,::-1]
    body,_=masks(rgb)
    ys,xs=np.where(body)
    height=int(np.ptp(ys)+1)
    y=(np.arange(len(body))-ys.min())/height
    x=np.arange(body.shape[1])
    lx=body.argmax(1)
    rx=body.shape[1]-1-body[:,::-1].argmax(1)
    pelvis=(y>.365)&(y<.56)
    blue=pigment(rgb)&pelvis[:,None]&body
    measurements={"height":height,"top":None,"blueSpan":0.}
    if view!="rear":
        # Watch the contour just above the navel, away from the raised hand.
        abdomen=(y>.319)&(y<.37)
        measures=projection(body,body)
        if measures is None:
            raise ValueError("Missing chest or abdomen contour")
        measurements.update(measures)
        # Count only the back half of the profile at these heights.
        # The far hand can extend forward, so use the centre between the
        # margins at the waist, which precedes the wrists.
        middle=np.median((lx[abdomen]+rx[abdomen])*.5)
        blue&=x[None,:]>middle
    counts=blue.sum(1)
    if np.any(counts>.0015*height):
        measurements.update(top=round(float(y[np.argmax(counts>.0015*height)]),5),
                            blueSpan=round(float(counts.max()/height),5))
    return measurements
