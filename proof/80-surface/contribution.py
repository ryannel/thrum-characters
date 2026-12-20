"""What really changed between two independent fits of consecutive prefixes.

Compare the first intersection on every sensor ray. Index ranges or vertex
provenance cannot measure contribution after topology changes. This overlay
does not participate in calibration, solving, scoring or clay rendering.
"""
from hashlib import sha256
from pathlib import Path
import cv2
import numpy as np


def difference(old,new,mask,threshold):
    """Classify coverage and signed movement without hiding extrapolation."""
    prior,z0=old
    visible,z1=new
    gained=mask&visible&~prior
    lost=mask&prior&~visible
    both=mask&prior&visible
    delta=z1-z0
    near=both&(delta>threshold)
    far=both&(delta< -threshold)
    rgba=np.zeros((*mask.shape,4),'uint8')
    rgba[gained]=[30,241,185,217]
    rgba[lost]=[252,62,132,230]
    rgba[near]=[255,195,54,165]
    rgba[far]=[83,149,255,177]
    def count(m):return int(np.count_nonzero(m))
    movement=np.percentile(np.abs(delta[both]),[50,95,100]).tolist() if both.any() else None
    stats=dict(newlyCovered=count(gained),lost=count(lost),common=count(both),total=count(mask),
               nearer=count(near),farther=count(far),thresholdMm=threshold,mm=movement,
               missingBoth=count(mask&~prior&~visible),outsideBefore=count(~mask&prior),
               outsideAfter=count(~mask&visible))
    return stats,rgba


def compatible(old,new,*,refinement=False):
    if refinement:
        if (not new.get("refined") or new.get("parentKey")!=old.get("key") or
                new.get("parentSolver")!=old.get("solverKey") or
                len(new["used"])!=10 or new["stage"]!=len(new["used"]) or
                any(old[k]!=new[k] for k in ("sheet","cameras","range","used","stage"))):
            raise ValueError("A refinement must use exactly its parent's evidence")
        return
    if (any(old[k]!=new[k] for k in ('sheet','cameras','range')) or
            old['used']!=new['used'][:-1] or old['stage']+1!=new['stage']):
        raise ValueError('Consecutive fits of one calibrated capture required')


def measure(s,old,new,*,refinement=False):
    from native_shape import LIMITS
    from shape_check import from_viewer,read
    from publish_step import WEB
    from third import lens
    from depth.section import raster_camera
    compatible(old,new,refinement=refinement)
    first,second=(from_viewer(s,item) for item in (old,new))
    threshold=read(LIMITS)['limits']['fine']['toleranceSpan']*s.fixture.span
    changes={}
    for key,camera in new['cameras'].items():
        c=lens(camera)
        w,h=s.shape(key)
        def cast(geometry,record):
            v,t=geometry
            hit,_,d=raster_camera(c,np.float32(c.project(v)),t,w,h,
                                  exterior_only=record.get('exteriorOnly',False))
            return hit>=0,d
        stats,overlay=difference(cast(first,old),cast(second,new),s.domain(key)[0],threshold)
        # Native RGBA. Avoid JPEG artefacts at the join and at single-pixel gaps.
        ok,png=cv2.imencode('.png',cv2.cvtColor(overlay,cv2.COLOR_RGBA2BGRA),
                            [cv2.IMWRITE_PNG_COMPRESSION,5])
        if not ok:raise OSError('Could not encode measured changes')
        filename=sha256(png).hexdigest()[:16]+'.delta.png'
        (WEB/filename).write_bytes(png)
        changes[key]=dict(**stats,image=filename,previous=old['key'],current=new['key'])
    return changes
