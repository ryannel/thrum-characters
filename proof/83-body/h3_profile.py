"""Visible profile and coverage comparisons. All distances are image measurements."""
import numpy as np
from h3_colour import pigment
from h3_metrics import masks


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
