"""Limit body fitting steps where separate sheets of the mesh cross.

Use the Phase 1 field, outline, screened normal and wrist operators. A
triangle orientation guard by itself cannot detect another limb moving
through a face. Keep the two sides separate before subdividing them.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
from h3_closure import (HOME,HERE,Surface,read,read_build,observations,
                        field,surface,outline,normal_fit,digest)
from h3_motion import adjusted,OPTIONS,joints
from h3_cameras import RAW,DIM
from h3_distal import Hands
from h3_wrist import isolate, supplied
from h3_intersections import detect, sources
from h3_refine import split, weight
from h3_patch import publish


def clear(origin,t,candidate,*,tag='',log=None):
    """Retreat on both sides of transverse intersections and blend the step."""
    if not np.isfinite(candidate).all():
        raise ValueError("Invalid movement")
    v=np.ascontiguousarray(candidate,'f')
    gain=np.ones(len(origin),'f')
    history=[]
    for i in range(19):
        count,marked=detect(v,t)
        history.append(count)
        if count==0:
            break
        if not i:
            kernel=surface.average(t,len(v))
        active=np.zeros(len(v),'f')
        active[t[marked].ravel()]=1.
        for _ in range(8):
            active=np.maximum(active,kernel@active)
        gain*=1.-np.sqrt(active)*(.48 if i<4 else 1.)
        v=(origin+(candidate-origin)*gain[:,None]).astype('f')
    else:
        raise ValueError("Could not separate triangles at "+tag+str(history))
    travel=np.linalg.norm(v-candidate,axis=1)
    report=dict(counts=history,limited=int((gain<1).sum()),maximumMm=float(travel.max()*1e3))
    if log is not None:
        log[tag]=report
    if tag:
        print(tag,history,report['limited'],round(report['maximumMm'],2),flush=True)
    return v


def shape(inputs,span,*,step=.006,levels=2):
    log={}
    data,origin=field.field(inputs,step,.38,truncation=.16,slack=.04)
    v,t=surface.exterior(data,origin,step,blur=.86,close=1,pairs=0)
    del data
    v=clear(v,t,surface.relax(v,t,pairs=3),tag='extract',log=log)
    proposed=outline.fit_outline(v,t,[e for e in inputs if e.silhouette],.38,step,passes=4)
    v=clear(v,t,proposed,tag='outline',log=log)
    proposed=normal_fit.refine(v.copy(),t,inputs,.38,step,steps=2)
    v=clear(v,t,proposed,tag='normal',log=log)
    targets=[replace(e,gain=e.gain*(4. if i==0 else 1.)) for i,e in enumerate(inputs)]
    for level in range(levels):
        v,t=split(v,t,weight(v,span)>.001)
        v=np.ascontiguousarray(v,'f')
        step*=.5
        w=weight(v,span)[:,None]
        candidate=surface.redistribute(v,t,passes=3,shrink=.04)
        trial=normal_fit.guarded_update(v,t,(candidate-v)*w)
        trial2=normal_fit.refine(trial.copy(),t,targets,.26,step,falloff=.045,
                                steps=2,power=9,smooth=5,bias=.045,slope=1.)
        proposed=normal_fit.guarded_update(trial,t,(trial2-trial)*w)
        v=clear(v,t,proposed,tag='detail'+str(level+1),log=log)
    return Surface(v.astype(float),t,np.zeros(len(v),'f')),log


def fit_prefix(series,n):
    files=read(HERE/'h3-turns.json')['files']
    _,working=observations(HOME,series,files)
    world,radius,targets=joints(series,working[:n],files)
    inputs,meta=adjusted(working[:n],world,radius,targets,OPTIONS['elbows'])
    first=inputs[0]
    span=read_build(HOME,series['builds'][first.name])['span']
    model,log=shape(inputs,span)
    with np.load(RAW/series['order'][0]/'fields.npz',allow_pickle=False) as t:
        p=t['pose'].astype(float)*np.array([*DIM,1.])
    p[:,:2]=(p[:,:2]+.5)*series['options'].get('factor',1)-.5
    hands=Hands(first,p,factor=6)
    model,wrist=isolate(model,hands,pitch=.001)
    count,_=detect(model.xyz,model.faces)
    print("Wrist",count,flush=True)
    if count:
        raise ValueError("Unresolved wrist crossings")
    estimated=hands.inferred(model)|supplied(model.xyz,hands)
    return replace(model,prior=estimated.astype('f')),dict(steps=log,wrist=wrist)


def build(series,token):
    cfg=dict(code={p:digest(HERE/(p+'.py')) for p in
                   ('h3_clearance','h3_patch','h3_motion','h3_intersections','h3_refine','h3_wrist')},
             native=sources())
    def operation(model,record):
        n=record['closure']['index']
        if (record['parent']!=series['builds'][series['stages'][n-1]['log']['view']]
                or record['settings']['motion']!=OPTIONS['elbows']):
            raise ValueError("Wrong baseline for this experiment")
        return fit_prefix(series,n)
    return publish(token,'clearance','Guarded closure',
                   "The rough fit pulls back where separate surface patches cross.",cfg,operation)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('parent')
    args=cli.parse_args()
    build(read(args.history),args.parent)
