"""Visible profile and coverage comparisons. All distances are image measurements."""
import numpy as np
import cv2
from h3_colour import pigment
from h3_publish import bank  # Initialise the shared gallery import path.
from h3_metrics import masks


BACK={"capture48_rear":"Original","capture48_rear2":"Anatomy","capture48_rear3":"Positive"}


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
        chest=(y>.225)&(y<.298)
        abdomen=(y>.319)&(y<.37)
        boundary=float(np.percentile(lx[chest],10))
        abdomen_x=float(np.median(lx[abdomen]))
        measurements.update(projection=round((abdomen_x-boundary)/height,5),
                            chest=round(boundary,1),abdomen=round(abdomen_x,1))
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
