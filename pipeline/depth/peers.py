"""Compare calibrated range observations on their own grids, without a mesh.

A peer can support a point, contradict it, occlude it or remain undecided.
Require the whole sampling footprint of a projection to agree before calling
it a match. Across an edge an interpolated range could be a fabricated hit.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from .rays import View


@dataclass(frozen=True)
class Footprint:
    view: View
    valid: np.ndarray
    low: np.ndarray
    high: np.ndarray
    outside: np.ndarray | None

    @classmethod
    def from_view(cls, view):
        if min(view.z.shape)<2:
            raise ValueError('A peer needs at least two samples per axis')
        # Index (y,x) holds the four surrounding pixel centres for any
        # continuous projection in [x,x+1) by [y,y+1).
        def reduce(a, fn):
            pair = fn(a[:,:-1],a[:,1:])
            return fn(pair[:-1],pair[1:])
        valid = reduce(view.valid,np.logical_and)
        lo = reduce(view.z,np.minimum)
        hi = reduce(view.z,np.maximum)
        outside = None
        if view.foreground is not None:
            outside = cv2.distanceTransform((~view.foreground).astype('uint8'),
                                            cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        for a in (valid,lo,hi,outside):
            if a is not None:
                a.setflags(write=False)
        return cls(view,valid,lo,hi,outside)


def change_of_frame(source, target):
    """Row-vector map between the (pixel x, pixel y, metric range) systems."""
    d = np.array([source.scale,-source.scale,1.])
    e = np.array([target.scale,-target.scale,1.])
    M = (source.R@target.R.T)*e[None,:]/d[:,None]
    return M, target.offset-source.offset@M


def compare(source, target, tolerance, *, rim=0., rows=96):
    """Classify every valid source ray in a different calibrated view.

    Positive range points towards the camera. A point behind the measured
    surface can be occluded. It cannot certify or falsify that surface.
    Beyond the other image, there is no evidence either way. The margin
    on a measured silhouette includes pixel-centre rounding and an optional
    erosion radius in target pixels. Missing depth is not a silhouette.
    """
    if (not np.isfinite(tolerance) or tolerance<=0 or not np.isfinite(rim)
            or rim<0 or int(rows)!=rows or rows<1):
        raise ValueError('Invalid range, sampling margin or row block')
    rows = int(rows)
    h,w = target.valid.shape
    M,b = change_of_frame(source.camera,target.view.camera)
    agree = np.zeros_like(source.valid)
    reject = np.zeros_like(source.valid)
    margin = tolerance*target.view.camera.scale+np.sqrt(.5)+rim
    numbers = dict(paired=0,behind=0,inFront=0,outside=0)
    for start in range(0,len(source.z),rows):
        y,x = np.where(source.valid[start:start+rows])
        if not len(x):
            continue
        y += start
        z = source.z[y,x]
        u,v,q = (x*line[0]+y*line[1]+z*line[2]+bias for line,bias in zip(M.T,b,strict=True))
        inside = (u>=0.)&(u<w)&(v>=0.)&(v<h)
        if not inside.any():
            continue
        y,x,u,v,q = (a[inside] for a in (y,x,u,v,q))
        i,j = v.astype(np.intp),u.astype(np.intp)
        paired = target.valid[i,j]
        a,c = target.low[i,j],target.high[i,j]
        confirmed = paired & (q-a<=tolerance) & (c-q<=tolerance)
        nearer = paired & (q-c>tolerance)
        if target.outside is not None:
            gap = target.outside[np.rint(v).astype(np.intp),np.rint(u).astype(np.intp)]
            missed = gap>margin
        else:
            missed = np.zeros_like(paired)
        agree[y,x] = confirmed
        reject[y,x] = nearer|missed
        numbers['paired'] += int(paired.sum())
        numbers['behind'] += int((paired&(a-q>tolerance)).sum())
        numbers['inFront'] += int(nearer.sum())
        numbers['outside'] += int(missed.sum())
    numbers['agree'] = int(agree.sum())
    numbers['ambiguous'] = numbers['paired']-numbers['agree']-numbers['inFront']-numbers['behind']
    numbers['unknown'] = int(source.valid.sum())-numbers['paired']-numbers['outside']
    return agree,reject,numbers


def evidence(source, peers, tolerance, *, rim=0., separation=np.pi/8):
    """Return observation counts, retaining both sides of any conflict."""
    if not 0<separation<=np.pi/2:
        raise ValueError('Require independent cameras')
    used = {}
    yes = np.zeros_like(source.valid,dtype=np.uint16)
    no = np.zeros_like(yes)
    for other in peers:
        key = other.view.name
        if key==source.name or abs(source.camera.R[2]@other.view.camera.R[2])>=np.cos(separation):
            continue
        if key in used or len(used)>=np.iinfo(yes.dtype).max:
            raise ValueError('Invalid peer list')
        positive,negative,used[key] = compare(source,other,tolerance,rim=rim)
        yes += positive
        no += negative
    return yes,no,used
