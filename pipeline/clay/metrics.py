"""Reproject visible geometry into fixed, common cameras. No texture or lighting."""
import numpy as np
import cv2
from base import unit,normals
from raster import interp, raster
from multifit import depth_scale
from .project import angular,normal_field,correspondences


def summary(a):
    if not len(a):
        return None
    return dict(mean=float(np.mean(a)),median=float(np.median(a)),p90=float(np.percentile(a,90)),n=int(len(a)))


def foreground(field):
    edge,_=cv2.findContours(field.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    return max(edge,key=cv2.contourArea)[:,0]


def silhouette(o,v,t,buff):
    pos,hit,bar,z=buff
    mask=hit>=0
    if o.cam.pitch>0 and getattr(o,'guided',False):
        # A downward view of the clothed rig projects shoulders ABOVE
        # the chin. The reference ends at the neck. Use anatomical height
        # before computing either direction of the same outline error.
        upper=t[v[t,1].min(1)>-143]
        mask=raster(pos,upper,o.w,o.h)[0]>=0
    img=np.zeros_like(mask,dtype='uint8')
    cv2.drawContours(img,[foreground(mask)],-1,1,-1)
    # Bidirectional screen distance, excluding the cropped base/shoulders.
    pred=foreground(img)
    ref=foreground(o.mask)
    limit=min(o.bottom-5,int(o.cam.y+o.cam.scale*122))
    def dist(a,b):
        x,y=a.T
        ok=(y<limit)&(y>0)&(x>0)&(x<o.w-1)
        seed=np.ones_like(img)
        seed[b[:,1],b[:,0]]=0
        return cv2.distanceTransform(seed,cv2.DIST_L2,5)[y[ok],x[ok]]/o.cam.scale
    forward=dist(pred,ref)
    backward=dist(ref,pred)
    report=summary(np.r_[forward,backward])
    report.update(toCapture=float(np.mean(forward)),toMesh=float(np.mean(backward)))
    return report


def measure(panels,v,t,body=None,*,stride=3):
    n=normals(v,t)
    metrics={}
    for key,o in panels.items():
        R=o.cam.R
        pos=o.cam.project(v)
        q,bar,z=raster(pos,t,o.w,o.h)
        item=dict(contourMm=silhouette(o,v,t,(pos,q,bar,z)))
        metrics[key]=item
        if body is not None and o.points is not None:
            rows,xy=correspondences(body,o.points)
            delta=np.linalg.norm(o.cam.project(rows)[:,:2]-xy,axis=1)/o.cam.scale
            item['landmarkMm']=summary(delta)
        if o.depth is None and o.normal is None:
            continue
        y,x=np.where(((q>=0)&(o.sdf>4))[::stride,::stride])
        x*=stride
        y*=stride
        k=q[y,x]
        p=interp(v,t,k,bar[y,x])
        projected=o.cam.normals(p,unit(interp(n,t,k,bar[y,x])))
        valid=(projected[:,2]>.4)&(p[:,1]>-112)
        if valid.sum()<100:
            continue
        if o.normal is not None:
            field=normal_field(o,np.c_[x,y],projected,valid)
            angles=angular(projected,field)
            item['normalDeg']=summary(angles[valid])
            if key=='front':
                xx,yy,zz=p.T
                face=valid&(zz>-42)
                regions={'eyes':(abs(yy)<14)&(abs(abs(xx)-31)<18),
                         'nose':(abs(xx)<20)&(yy<0)&(yy>-49),
                         'cheek':(abs(xx)>20)&(yy<-15)&(yy>-65),
                         'mouth':(abs(xx)<30)&(yy<-49)&(yy>-81),
                         'chin':(yy<=-81)}
                item['regionsDeg']={k:summary(angles[face&m]) for k,m in regions.items()}
        if o.depth is not None:
            target=z[y,x][valid]
            raw=o.depth[y,x][valid]
            a,b,conf=depth_scale(raw,target)
            item['depthConfidence']=float(conf)
            if conf>0:
                item['relativeDepthMm']=summary(abs(raw*a+b-target))
    return metrics


def channels(items):
    return {field:[name for name,entry in items.items() if entry.get(field)]
            for field in ('contourMm','normalDeg','relativeDepthMm','landmarkMm')}


def paired_values(a,b):
    """Keep denominators identical when a depth transform loses confidence.

    The list of excluded observations is part of the result. This comparison
    is for diagnostics. The fit itself still rejects loss of required data.
    """
    left,right=channels(a),channels(b)
    common={k:[i for i in v if i in right[k]] for k,v in left.items()}
    excluded={k:sorted(set(left[k])^set(right[k])) for k in common if set(left[k])!=set(right[k])}
    return common,excluded,values(a,common),values(b,common)


def values(items,required=None):
    fixed=channels(items) if required is None else required
    def avg(field,key):
        return np.mean([items[k][field][key] for k in fixed[field]])
    result={}
    for metric,names in fixed.items():
        if names and all(items.get(k,{}).get(metric) for k in names):
            result[metric]=float(.5*avg(metric,'mean')+.5*avg(metric,'median'))
    regions=items.get('front',{}).get('regionsDeg')
    if regions and all(regions.values()):
        result['faceDeg']=float(np.mean([m['mean'] for m in regions.values()]))
    return result


def compare(candidate,baseline):
    # RMS of dimensionless relative losses. Penalise a large regression
    # even when another region can be made nearly perfect.
    if not baseline:
        raise ValueError('No measurements available')
    ratios=[]
    for field,x in baseline.items():
        if field not in candidate or not np.isfinite(candidate[field]) or candidate[field]<0:
            return float('inf')
        if not np.isfinite(x) or x<0:
            raise ValueError('Invalid baseline')
        ratios.append((candidate[field]+1.e-6)/(x+1.e-6))
    return float(np.sqrt(np.mean(np.square(ratios))))


def aperture(front,pts,skin,eyes):
    """Measure exposed globe against two captured lid loops in the frontal image."""
    from orbital import RINGS
    s=front.cam.scale
    def layer(part):
        v,t=part
        return raster(front.cam.project(v),t,front.w,front.h)[2]
    shown=layer(eyes)>layer(skin)+.001
    out=[]
    for top,bottom,center in RINGS:
        poly=pts[top+bottom[-2:0:-1]]
        ideal=cv2.fillPoly(np.zeros_like(shown,'uint8'),[np.rint(poly).astype('int32')],1)>0
        local=shown.copy()
        local[:,(np.arange(front.w)-front.cam.x)*(pts[center,0]-front.cam.x)<0]=False
        out.append(dict(iou=float((local&ideal).sum()/max(1,(local|ideal).sum())),
                        outsideMm2=float((local&~ideal).sum()/s**2),missingMm2=float((ideal&~local).sum()/s**2)))
    return out
