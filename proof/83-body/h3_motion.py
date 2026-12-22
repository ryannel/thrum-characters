"""Test pose disagreement while leaving all native observations unchanged.

The accepted front supplies approximate positions at limb centres. Compare
two independent changes to the working fields, in-plane displacement and
a smoothly varying depth origin. Always score on the original cameras.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi

from h3_closure import (HOME, HERE, OUTPUT, read, read_build, encode, atomic, digest,
                        observations, on_grid, close, checks, LIMIT, surface)
from h3_cameras import PAIRS, DIM, complete, centres, prepare_front, read_photo, RAW
from depth.rays import face_geometry


def joints(series,projection,files):
    """The first view defines scale and the target pose. Ignore check photos."""
    span=read_build(HOME,series['builds'][projection[0].name])['span']
    first = prepare_front(read_photo(series['order'][0],files,span,
                          factor=series['options'].get("factor",1)))
    if first.view.camera.record()!=projection[0].camera.record():
        raise ValueError("Check front calibration")
    world = centres(first)
    x,y = np.rint(first.joints[PAIRS,:2]).astype(int).T
    radius = complete(first.view)[0][y,x]-world[:,2]
    targets = []
    for job,sensor in zip(series['order'],projection):
        path=RAW/job/'fields.npz'
        if digest(path)!=files[job]['fields.npz']:
            raise ValueError('Changed landmarks')
        with np.load(path,allow_pickle=False) as t:
            points=t['pose'][PAIRS]
        pixels=(points[:,:2]*DIM+.5)*(np.array(sensor.z.shape[::-1])/DIM)-.5
        targets.append((pixels,points[:,2]))
    return world,radius,targets


def measurements(e,world,radius,observation):
    """Compute apparent motion in sensor metres. Reject occluded joints."""
    xy,confidence=observation
    p=e.camera.project(world)
    delta=(xy-p[:,:2])/e.camera.scale
    valid=ndi.map_coordinates(e.valid.astype('f'),xy[:,::-1].T,order=1)>.98
    z=ndi.map_coordinates(e.z,xy[:,::-1].T,order=1)
    dz=z-p[:,2]-radius
    # In a near profile, one set of joints is behind the other. The
    # occluding arm or leg cannot measure motion of the far limb.
    pair=np.arange(len(p))^1
    overlap=np.linalg.norm(p[:,:2]-p[pair,:2],axis=1)<1.7*radius*e.camera.scale
    behind=p[:,2]+radius < p[pair,2]-radius[pair]
    ok=(valid & (confidence>.35) & (np.linalg.norm(delta,axis=1)<.09)
        & (np.abs(dz)<.125) & ~(overlap&behind))
    error=np.c_[delta,dz]
    return p,error,ok


def ease(x):
    t = np.clip(x,0.,1.)
    return t*t*(3.-2.*t)


def displacement(e,p,radius,error,ok,limbs):
    """Interpolate along each visible segment and taper across its boundary."""
    y,x=np.ogrid[:len(e.z),:e.z.shape[1]]
    total=np.zeros((*e.z.shape,3),'f')
    weight=np.zeros(e.z.shape,'f')
    legs=[(4,6),(6,8)] if 'legs' in limbs else []
    arms=[(0,2),(2,10)] if {'arms','forearms'}.intersection(limbs) else []
    for m,n in arms+legs:
        for i,j in [(m,n),(m+1,n+1)]:
            if not (ok[i] or ok[j]):
                continue
            start=p[i,:2]
            length=p[j,:2]-start
            if length@length < 10:
                continue
            t=((x-start[0])*length[0]+(y-start[1])*length[1])/(length@length)
            t=np.clip(t,0.,1.)
            distance=np.hypot(x-start[0]-t*length[0],y-start[1]-t*length[1])/e.camera.scale
            width=radius[i]+t*(radius[j]-radius[i])
            width=np.clip(width,.032,.069)
            w=ease((3.3-distance/width)/1.8)
            if m==0 and 'forearms' in limbs:
                # The upper arm regularly overlaps the chest in profile.
                # Do not let an occluded shoulder change torso depth.
                w*=ease((t-.52)/.36)
            # Confidence vanishes for an invisible endpoint. Bound high
            # depth residuals at the joint to limit extrapolation.
            left=w*(1-t)*ok[i]
            if m==0 and 'forearms' in limbs:
                left*=0.
            right=w*t*ok[j]
            contribution=left[...,None]*error[i]+right[...,None]*error[j]
            total+=contribution
            weight+=w
    return total/np.maximum(weight[...,None],1.)


def align(e,p,radius,error,ok,*,xy=0.,depth=0.,limbs=('arms',)):
    """Sample from the original location and preserve invalid regions."""
    if not 0<=xy<=1 or not 0<=depth<=1:
        raise ValueError("Correction gain outside 0 to 1")
    shift=displacement(e,p,radius,error,ok,limbs)
    y,x=np.indices(e.z.shape,dtype='f')
    u=x+shift[:,:,0]*(xy*e.camera.scale)
    v=y+shift[:,:,1]*(xy*e.camera.scale)
    def warp(a):
        return cv2.remap(a.astype('f'),u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    mask=warp(e.domain)>.5
    support=warp(e.valid)
    z=warp(np.where(e.valid,e.z,0.))/np.maximum(support,.001)
    normal=warp(np.where(e.valid[:,:,None],e.normal,0.))
    length=np.linalg.norm(normal,axis=2)
    valid=mask&(support>.75)&(length>.3)
    normal/=np.maximum(.001,length[:,:,None])
    z-=depth*shift[:,:,2]
    return replace(e,domain=mask,normal=normal,z=np.where(valid,z,0.),valid=valid)


def measure_limb(model,view,world,radius):
    c=view.camera
    hit,z=on_grid(c,model,view.z.shape)
    normal,_=face_geometry(model.xyz,model.faces)
    y,x=np.ogrid[:len(z),:z.shape[1]]
    out=[]
    for i,j in ((3,11),(2,10)):
        start,end=c.project(world[[i,j]])[:,:2]
        length=end-start
        t=((x-start[0])*length[0]+(y-start[1])*length[1])/(length@length)
        dist=np.hypot(x-start[0]-t*length[0],y-start[1]-t*length[1])/c.scale
        area=(t>0.)&(t<.9)&(dist<.065)
        region=view.valid&area
        seen=(hit>=0)&area
        shared=region&seen
        dot=np.einsum("ij,ij->i",normal[hit[shared]]@c.R.T,view.normal[shared])
        val=abs(z[shared]-view.z[shared])
        out.append(dict(iou=float((seen&view.foreground).sum()/(seen|(area&view.foreground)).sum()),
                        covered=float(shared.sum()/region.sum()),
                        p90=float(1000*np.percentile(val,90)),
                        agreeing=float(np.sum(dot>np.cos(np.radians(25)))/region.sum()),
                        opposed=float(np.sum(dot<0)/region.sum())))
    return out


def adjusted(inputs,world,radius,targets,strategy):
    if not strategy:
        return inputs,[]
    selected=[inputs[0]]
    report=[]
    for e,seen in zip(inputs[1:],targets[1:],strict=True):
        p,error,ok=measurements(e,world,radius,seen)
        report.append(dict(name=e.name,valid=ok.tolist(),residualMm=np.round(error*1e3,2).tolist()))
        selected.append(align(e,p,radius,error,ok,**strategy))
    return selected,report


OPTIONS={'control':{},'range':dict(depth=.8),'move':dict(xy=.8),
         'both':dict(xy=.8,depth=.8),'gentle':dict(xy=.5,depth=.5),
         'limbs':dict(xy=.8,depth=.8,limbs=['arms','legs']),
         'elbows':dict(depth=.8,limbs=['forearms']),
         'nudge':dict(xy=.35,depth=.8,limbs=['forearms'])}


def study(series,count,names):
    files=read(HERE/'h3-turns.json')['files']
    raw,working=observations(HOME,series,files)
    inputs=working[:count]
    world,radius,targets=joints(series,inputs,files)
    report={}
    for label in names:
        views,residuals=adjusted(inputs,world,radius,targets,OPTIONS[label])
        model=close(views,.006)
        arms=measure_limb(model,raw[0],world,radius)
        scores=checks.measure(model,[raw[0],*raw[len(working):]],LIMIT)
        unused=[v for k,v in scores.items() if k.startswith('Check ')]
        average=np.mean([[v['iou'],v['depth']['within'],v['angle']['within']] for v in unused],axis=0)
        topology=surface.topology(model.xyz,model.faces)
        report[label]=dict(arms=arms,measurements=residuals,checks=average.tolist(),topology=topology)
        print(label,topology['euler'],'check',np.round(100*average,2),'arms',
              [(round(x['iou']*100,1),round(x['agreeing']*100,1),round(x['p90'],2)) for x in arms],flush=True)
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('--count',type=int,default=6)
    cli.add_argument('--use',nargs='+',choices=OPTIONS,default=list(OPTIONS))
    args=cli.parse_args()
    output=study(read(args.history),args.count,args.use)
    atomic(OUTPUT/(args.history.stem+'-pose.json'),encode(output))
