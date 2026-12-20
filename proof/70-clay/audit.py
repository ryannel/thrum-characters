"""Read the actual GLBs *after* fitting. Use matched cameras and record regressions."""
from copy import copy
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from replay import CACHE, HERE, ROOT, digest
from plates import geometry, raster, save
from clay import metrics
from clay.fit import initialise,evidence
from clay.observations import unpack
from clay.project import Camera,calibrate


def surface(path):
    vertices=[]
    triangles=[]
    for name,p,t,n in geometry(path):
        # The old Face and Features are separate draw calls for the same head.
        if name in ('Face','Features','Skin'):
            triangles.append(t.astype(int)+sum(len(a) for a in vertices))
            vertices.append(p)
    return np.vstack(vertices),np.vstack(triangles)


def realign(o,v,t):
    """Second check only. Remove nuisance placement from the outline comparison
    separately for each model, allowing translation and uniform scale only."""
    base=o.cam
    depth=raster(base.project(v),t,o.w,o.h)[0]
    xy=metrics.foreground(depth>=0)
    xy=xy[(xy[:,1]<min(base.y+105*base.scale,o.bottom-6))&(xy[:,1]>0)]
    def f(params):
        candidate=xy+params[:2]*base.scale+params[2]*(xy-[base.x,base.y])
        sdf=map_coordinates(o.sdf,candidate.T[::-1],order=1,mode='nearest',output=float)
        return (sdf-.8)/base.scale
    bounds=np.array([12.,12.,.12])
    x,y,s=least_squares(f,np.zeros(3),bounds=(-bounds,bounds),loss='soft_l1',f_scale=2.).x
    other=copy(o)
    other.cam=Camera(base.x+x*base.scale,base.y+y*base.scale,base.scale*(1+s),base.yaw,base.pitch)
    return other


def paired(panels,old,new,*,register=False):
    items=[]
    for vertices,triangles in (old,new):
        views=panels if not register else {k:realign(o,vertices,triangles) for k,o in panels.items()}
        result=metrics.measure(views,vertices,triangles)
        for k,r in result.items():
            r['camera']=views[k].cam.as_array().tolist()
        items.append(result)
    a,b=items
    channels=metrics.channels(a)
    for field,names in channels.items():
        channels[field]=[k for k in names if field in b[k]]
    before,after=[metrics.values(item,channels) for item in items]
    delta={k:after[k]-before[k] for k in before if k in after}
    changes={}
    missing=[]
    for name in a:
        row={}
        for key in channels:
            if (key in a[name])!=(key in b[name]):
                missing.append([name,key])
            if name in channels[key]:
                row[key]=b[name][key]['mean']-a[name][key]['mean']
        for k,old_region in a[name].get('regionsDeg',{}).items():
            new_region=b[name].get('regionsDeg',{}).get(k)
            if old_region and new_region:
                row[k+'Deg']=new_region['mean']-old_region['mean']
        changes[name]=row
    worse={k:{field:f for field,f in row.items() if f>0} for k,row in changes.items()}
    return dict(previous=before,latest=after,change=delta,meanChanges=changes,
                regressions={k:r for k,r in worse.items() if r},unpaired=missing,
                channels=channels,views=dict(previous=a,latest=b))


def contour_image(o,old,new):
    a=o.image.copy()
    for (v,t),color in [(old,(180,54,149)),(new,(4,155,140))]:
        hit=raster(o.cam.project(v),t,o.w,o.h)[0]
        edge=metrics.foreground(hit>=0)
        cv2.polylines(a,[edge],True,color,2,cv2.LINE_AA)
    band=np.zeros((420,358,3),np.uint8)+246
    s=min(406/o.h,348/o.w)
    im=cv2.resize(a,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    h,w=im.shape[:2]
    band[(420-h)//2:(420-h)//2+h,(358-w)//2:(358-w)//2+w]=im
    cv2.putText(band,o.name,(12,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(38,55,61),1,cv2.LINE_AA)
    return band


def audit(name,dense,control):
    tag=name+('-dense' if dense else '-sparse')
    out=HERE/(tag if control else name)
    latest=out/'clay.glb'
    previous=HERE.parent/('69-dense' if dense else '67-direct')/name/'head.glb'
    report=json.loads((out/'report.json').read_text())
    lock=json.loads((HERE/'freeze.json').read_text())
    if report['sha256']!=digest(latest) or report['code']!=lock['code'] or report['templates']!=lock['templates']:
        raise ValueError('Unverified build')
    train,points,meta=unpack(CACHE/tag)
    if meta['fit']!=report['fit'] or meta['inputs']!=report['inputs']:
        raise ValueError('Fit inputs changed')
    body,s,p=initialise(train,points,meta['recipe'])
    held,_,_=unpack(CACHE/tag,held=True)
    ref=s.smooth(body)
    for o in held.values():
        o.cam=calibrate(o,ref,s.tri,body)
    metrics.measure(held,ref,s.tri)
    old,new=surface(previous),surface(latest)
    result=dict(previous=digest(previous),latest=digest(latest),code=report['code'],
                heldEvidence=evidence(held),heldDigest=meta['test'])
    for split,panels in [('fit',train),('held',held)]:
        result[split]=paired(panels,old,new)
        result[split+'Realigned']=paired(panels,old,new,register=True)
        for k in [split,split+'Realigned']:
            print(tag,k,flush=True)
            print({key:tuple(round(result[k][item][key],3) for item in ('previous','latest'))
                   for key in result[k]['change']},flush=True)
    # The sparse input has a second frontal image and no held depth maps.
    selected=list(held.values()) if dense else [train[k] for k in ('left','right')]+list(held.values())
    panels=[contour_image(o,old,new) for o in selected]
    save(out/'outlines.jpg',np.hstack(panels))
    (out/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('name')
    args.add_argument('--dense',action='store_true')
    args.add_argument('--control',action='store_true')
    a=args.parse_args()
    audit(a.name,a.dense,a.control)
