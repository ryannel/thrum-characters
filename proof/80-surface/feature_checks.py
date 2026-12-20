"""Evaluate the original section and local relief on a reloaded neutral GLB.

Anatomical labels only choose where to read results. All measurements use
the same cameras, source and mesh as the whole-view comparison. No profile
or feature moves to follow a candidate.
"""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from surface_support import CACHE_ROOT,read,verify_mesh,sensor,require,name,sha
from depth.section import raster_camera
from depth.inspection import angle
from depth.shell.deviation import detail
from clay.neutral_export import read as load
from raster import interp,sample
from base import unit


def sections(depth,valid,camera,span):
    """Same strict chord endpoints, 0.2 mm grid and filter as 78-depth/trace.py."""
    ratio=span/62.5
    lines=[]
    require(not getattr(camera,'inverse_distance',0.),"The section requires the fixed front camera")
    for height,radius in zip((5,12,19,26,31,35,37),(14,17,21,24,25,25,25)):
        x=np.arange(-180,180)/5
        x=x[np.abs(x)<radius]
        xx,yy=np.meshgrid(x,height+np.arange(-5,5)/5.)
        xy=np.float32(camera.offset[:2]+np.dstack((xx,yy))*camera.scale*ratio)
        support=sample(np.float32(valid),xy)>=1.
        entry=dict(belowPupils=height*ratio,halfChord=radius*ratio,
                   samples=support.size,missing=int((~support).sum()),width=None,height=None)
        if support.all():
            d=gaussian_filter1d(sample(depth,xy).mean(0).astype(float),3.)
            relative=d-np.linspace(d[0],d[-1],len(x))
            above=relative>.5*relative.max()
            entry.update(width=float(np.ptp(x[above])*ratio) if above.any() else 0.,
                         height=float(relative.max()))
        lines.append(entry)
    return lines


def outlines(domain,visible,c,p):
    """Signed extension in the profile projection on original sensor rows."""
    require(abs(c.R[0,2])>.8 and visible.shape==domain.shape,"Expected matched side cameras")
    def first(mask):return np.argmax(mask if c.R[0,2]<0 else mask[:,::-1],axis=1)
    available=domain.any(1)
    both=available&visible.any(1)
    delta=(first(domain)-first(visible))/c.scale
    y=(np.arange(len(domain))-c.offset[1])/c.scale
    boundaries=[0.,*(-p[[5,2,17,152],1])]
    result={}
    for title,b,e in zip(('bridge','tip','mouth','chin'),boundaries,boundaries[1:]):
        inside=(y>=b)&(y<e)
        q=delta[inside&both]
        result[title]=dict(rows=int((inside&available).sum()),absent=int((inside&available&~both).sum()),
            median=float(np.median(q)) if q.size else None,
            p95=float(np.percentile(abs(q),95)) if q.size else None)
    return result


# Same reference windows for every face. Deliberately separate each eye.
MARKS=dict(bridge=([168,6,195,5],.17,.029),tip=([4,1,98,327,2],.062,.067),
           leftFrameLid=([33,133,159,145],.071,.078),rightFrameLid=([263,362,386,374],.071,.078),
           lips=([61,291,0,17],.07,.058),chin=([17,152],.44,.024),
           cheeks=([117,346,205,425],.06,.15),brow=([10,70,300],.06,.08))


def local(n,hit,bar,t,p,c,ref,depth,actual,visible,vd,vn,span,limits):
    """Retain the source denominator even if samples in a feature go missing."""
    rows={}
    for name,(indices,ex,ey) in MARKS.items():
        uv=p[indices]*[1.,-1.]
        pad=span*np.array([ex,ey])
        scale=c.scale
        x0,y0=np.maximum(0,np.floor(c.offset[:2]+scale*(uv.min(0)-pad)).astype(int))
        x1,y1=np.minimum(hit.shape[::-1],np.ceil(c.offset[:2]+scale*(uv.max(0)+pad)).astype(int)+1)
        w=np.s_[y0:y1,x0:x1]
        ok=visible[w]
        valid_depth=vd[w]
        valid_normal=vn[w]
        allow=ok&valid_normal
        measured=unit((ref[w].astype('f')-127.5)/np.float32([-127.5,127.5,127.5]))
        predicted=np.zeros_like(measured)
        if allow.any():
            predicted[allow]=unit(interp(n,t,hit[w][allow],bar[w][allow])@c.R.T)
        sigma=c.scale*span
        summary,_,_=detail(measured,predicted,allow,sigma)
        signal=summary(slice(None),slice(None))
        d=(actual[w]-depth[w])[valid_depth&ok]
        a=angle(measured,predicted)[allow]
        def quality(errors,mask,key):
            m=abs(errors)
            return dict(valid=int(mask.sum()),missing=int(mask.sum()-m.size),
                        within=float((m<=limits[key]).sum()/mask.sum()) if mask.any() else None,
                        median=float(np.median(m)) if m.size else None,
                        p95=float(np.percentile(m,95)) if m.size else None)
        rows[name]=dict(box=list(map(int,[x0,y0,x1-x0,y1-y0])),depth=quality(d,valid_depth,'depth'),
                        normal=quality(a,valid_normal,'angle'),relief=signal)
    return rows


def review(case,seed,tag,stage):
    cache=CACHE_ROOT/"sheets"/case/f"{seed}-clean"
    folder=cache/f"{tag}-{stage:02d}"/"sculpt"
    stamp,card=verify_mesh(cache,folder,case,seed,stage)
    v,t,n=load(folder/"head.glb")
    reg=cache/"registered"
    require(sha(reg/"cameras.json")==stamp["startingCameras"],"Initial camera mismatch")
    span=read(reg/"cameras.json")["span"]
    with np.load(reg/"scaffold.npz") as file:p=file["p"]
    output=dict(export=card["key"],sheet=card["sheet"],calibration=stamp["calibrationHash"],
                stage=stage,span=span,referenceLandmarks=sha(reg/"scaffold.npz"))
    for k in ('front','left','right'):
        c,domain,vd,vn,z,raw,audit=sensor(cache,case,card,k,folder)
        hit,b,d=raster_camera(c,np.float32(c.project(v)),t,*domain.shape[::-1],
                              exterior_only=card['exteriorOnly'])
        seen=hit>=0
        if k=='front':
            limits=dict(depth=audit['rays']['agreement']['depth']['tolerance'],
                        angle=audit['rays']['angle10']['tolerance'])
            output.update(source=sections(z,vd,c,span),sculpt=sections(d,seen,c,span),
                         limits=limits,regions=local(n,hit,b,t,p,c,raw,z,d,seen,vd,vn,span,limits))
        else:
            output[k]=outlines(domain,seen,c,p)
    return output


if __name__=="__main__":
    pr=argparse.ArgumentParser(description=__doc__)
    pr.add_argument("people",nargs="+",type=name)
    pr.add_argument("--seed",type=int,default=137)
    pr.add_argument("--tag",type=name,required=True)
    pr.add_argument("--out",type=Path,required=True)
    pr.add_argument("--stage",type=int,default=10)
    args=pr.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    for person in args.people:
        stats=review(person,args.seed,args.tag,args.stage)
        (args.out/(person+'.json')).write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
        print(person,stats['export'],*[stats[k][2]['width'] for k in ('source','sculpt')],
              'profile tip',*[stats[k]['tip']['median'] for k in ('left','right')],flush=True)

