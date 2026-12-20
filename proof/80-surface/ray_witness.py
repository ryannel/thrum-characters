"""Audit one ray against exact silhouette pixels in all calibrated cameras.

Every interval is in source-camera millimetres. A positive-length interval
is necessary for a common surface sample. Passing this test does not imply
visibility or depth/normal agreement. Boundary-only coincidences do not
provide positive-width support. All view scores retain conflicting pixels.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from surface_support import CACHE_ROOT,verify_mesh,sensor,require,name


def walk(camera, mask, ends, bounds):
    """Intersect the projection of a segment with the occupied pixel squares.

    u and v are affine in source depth divided by an affine denominator.
    Multiplication by the (positive) denominator makes a half-pixel crossing
    a linear solve. No sampling stride can skip a small interval.
    """
    q=camera.project(ends)
    inv=getattr(camera,'inverse_distance',0.)
    d=1.-inv*(q[:,2]-camera.offset[2])
    if not np.all(np.isfinite(q)) or np.any(d<=0.) or bounds[0]>=bounds[1]:
        raise ValueError("Invalid ray bounds or crossing a camera plane")
    cuts=[np.array([0.,1.])]
    for k,n in enumerate(mask.shape[::-1]):
        edge=np.arange(n+1)-.5
        a,b=d[:,None]*(q[:,k,None]-edge)
        valid=(a>0.)!=(b>0.)
        cuts.append(a[valid]/(a[valid]-b[valid]))
    cuts=np.unique(np.clip(np.concatenate(cuts),0.,1.))
    u=(cuts[1:]+cuts[:-1])*.5
    p=camera.project(ends[:1]+u[:,None]*(ends[1:]-ends[:1]))
    x,y=np.floor(p[:,:2]+.5).T.astype(int)
    ok=(x>=0)&(x<mask.shape[1])&(y>=0)&(y<mask.shape[0])
    ok[ok]=mask[y[ok],x[ok]]
    ids=np.flatnonzero(np.diff(np.r_[False,ok,False])).reshape(-1,2)
    return (bounds[0]+(bounds[1]-bounds[0])*cuts[ids]).tolist()


def common(a,b):
    return [[max(i,k),min(j,l)] for i,j in a for k,l in b if max(i,k)<min(j,l)]


def conflicts(intervals):
    """Minimal incompatible subsets, so unrelated views are never blamed."""
    from itertools import combinations
    bad=[]
    for n in range(1,len(intervals)+1):
        for keys in combinations(intervals,n):
            if any(set(c).issubset(keys) for c in bad):
                continue
            possible=intervals[keys[0]]
            for k in keys[1:]:
                possible=common(possible,intervals[k])
            if not possible:
                bad.append(keys)
    return bad


def examine(case,seed,tag,view,x,y,bounds):
    from clay.neutral_export import read as load
    from depth.section import raster_camera
    cache=CACHE_ROOT/"sheets"/case/f"{seed}-clean"
    folder=cache/f"{tag}-10"/"sculpt"
    stamp,card=verify_mesh(cache,folder,case,seed,10)
    v,t,n=load(folder/"head.glb")
    require(view in card['used'],"Camera missing")
    c,m,valid,_,z,_,_=sensor(cache,case,card,view,folder)
    require(0<=x<m.shape[1] and 0<=y<m.shape[0] and m[y,x],"Pixel outside the source")
    runs=np.flatnonzero(np.diff(np.r_[False,m[:,x],False])).reshape(-1,2)
    start,end=next((i,j) for i,j in runs if i<=y<j)
    hit,_,d=raster_camera(c,np.float32(c.project(v)),t,*m.shape[::-1],exterior_only=True)
    visible=start+np.flatnonzero(hit[start:end,x]>=0)
    ends=c.unproject(np.column_stack([[x,x],[y,y],bounds]))
    intervals={}
    hashes={}
    possible=[bounds]
    for k in card['used']:
        cam,domain,*_,audit=sensor(cache,case,card,k,folder)
        hashes[k]=audit['source']
        if k==view:continue
        intervals[k]=walk(cam,domain,ends,bounds)
        possible=common(possible,intervals[k])
    return dict(person=case,solver=card['solverKey'],export=card['key'],sheet=card['sheet'],
                glb=card['neutralGlb']['sha256'],calibration=stamp['calibrationHash'],sources=hashes,
                view=view,xy=[x,y],modelMm=bounds,referenceDepth=float(z[y,x]) if valid[y,x] else None,
                sourceColumnRuns=runs.tolist(),sourceRun=[int(start),int(end)],
                lastSourceRow=int(end-1),lastRenderedRow=int(visible[-1]) if len(visible) else None,
                renderedDepth=float(d[y,x]) if hit[y,x]>=0 else None,intervals=intervals,common=possible,
                minimalConflicts=conflicts(intervals))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',type=name)
    p.add_argument('view')
    p.add_argument('x',type=int)
    p.add_argument('y',type=int)
    p.add_argument('--seed',type=int,default=137)
    p.add_argument('--tag',type=name,required=True)
    p.add_argument('--bounds',nargs=2,type=float,default=[-250.,250.])
    p.add_argument('--out',type=Path,required=True)
    args=vars(p.parse_args())
    out=args.pop('out')
    result=examine(**args)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result['xy'],result['common'],result['minimalConflicts'])
