"""Cross-camera diagnostics from the maps alone. Never deform a reference."""
import numpy as np
import cv2
from raster import sample


def compare(view, other):
    """Project measured points into another camera.

    A sample in front of the first surface contradicts it. A deeper sample
    can be hidden, so the test is directional. Return the signed gap for
    common rays, plus distance outside the foreground for unsupported ones.
    """
    y,x = np.where(view.valid)
    world = view.camera.unproject(np.column_stack((x,y,view.z[y,x])))
    target = other.camera.project(world)
    xy = target[:,:2]
    h,w = other.z.shape
    x2,y2 = xy.T
    inside = (x2>=0)&(y2>=0)&(x2<w-1)&(y2<h-1)
    # A cropped field of view provides no negative evidence outside it.
    covered = inside & (sample(other.valid.astype('f'),xy)>.999)
    gap = target[:,2]-sample(other.z,xy)
    silhouette = other.valid if other.foreground is None else other.foreground
    outside = cv2.distanceTransform((~silhouette).astype('uint8'),cv2.DIST_L2,5)
    distance = sample(outside,xy)/other.camera.scale
    violation = np.where(covered,np.maximum(gap,0),np.where(inside,distance,0))
    return violation,covered,gap


def conflicts(view, others, scale):
    """Map-only, fixed first-surface contradictions, before any fit."""
    rows = {}
    worst = np.zeros(view.z.shape,'f')
    for peer in others:
        if peer.name==view.name:
            continue
        violation,covered,gap = compare(view,peer)
        worst[view.valid] = np.maximum(violation,worst[view.valid])
        rows[peer.name] = dict(common=int(covered.sum()),pixels=int(len(gap)),
            inFront=int(np.sum(covered&(gap>scale))),outside=int(np.sum((~covered)&(violation>scale))),
            behindOrOccluded=int(np.sum(covered&(gap < -scale))),
            within=int(np.sum(covered&(abs(gap)<=scale))),
            violationP95=float(np.percentile(violation,95)))
    return worst, rows
