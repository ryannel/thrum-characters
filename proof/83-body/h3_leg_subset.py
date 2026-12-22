"""Calibrate feet with a subset or a reduced range weight on one camera.

Every input is from the original fitted camera set. The same cropped maps,
truncation distance and shin gauge apply to every variant. Check slope and
independent toe windows as well as silhouette agreement.
"""
from dataclasses import replace
import numpy as np
from h3_closure import (HOME,HERE,read_build,digest,read,Surface)
from h3_foot_fit import sensors,legs,attach,support,sensor_grid
from h3_forefoot import build as toes
from h3_patch import publish
from h3_folds import report
from h3_transverse import detect


def subset(fields,include,*,rear=1.,outline=True):
    if (len(include)<3 or len(set(include))!=len(include) or include[0]!=0
            or min(include)<0 or max(include)>=len(fields) or not 0<=rear<=1):
        raise ValueError('Check fitted camera subset')
    active=[]
    for i in include:
        f=fields[i]
        if f.name=='Rear':
            if not rear and not outline:
                raise ValueError('Exclude a silent rear view instead')
            # A zero normal makes both field reliability and normal-fit
            # confidence zero. Keep the range for grid bounds and retain
            # a full-strength contour vote. Exposure requires positive gain.
            f=(replace(f,gain=rear,silhouette=outline) if rear else
               replace(f,normal=np.zeros_like(f.normal),silhouette=True))
        active.append(f)
    return active


def trial(fields,include,*,rear=1.,outline=True,blur=.004):
    selected=subset(fields,include,rear=rear,outline=outline)
    v,t,steps=legs(selected,step=.0035,levels=1,blur=blur)
    if detect(v,t)[0]:
        raise ValueError('Intersecting legs')
    folds=report(Surface(v,t,np.zeros(len(v),'f')))['shins']
    return v,t,dict(steps=steps,folds=folds,floor=support(v),
                    views=[f.name for f in selected])


def calibrate(series,token,*,amount=.75,omit=(),rear=1.,outline=True,blur=.004):
    guide=read_build(HOME,token)
    n=guide['closure']['index']
    if (n!=len(series['order']) or [f['job'] for f in guide['frames'] if f['used']]!=series['order']
            or not set(omit)<={f['name'] for f in guide['frames'][:n]}):
        raise ValueError('Unknown shot or membership')
    indices=[i for i,f in enumerate(guide['frames'][:n]) if f['name'] not in omit]
    cfg=dict(legs=indices,amount=amount,rear=rear,outline=outline,blur=blur,code={
        p:digest(HERE/('h3_'+p+'.py')) for p in ('leg_subset','leg_cameras','foot_fit','ground',
            'optics','folds','patch','local_relief','refine','wrist')})
    def process(m,row):
        inputs,_,_,offsets=sensors(series,row,n,amount,True,m)
        v,t,log=trial(inputs,indices,rear=rear,outline=outline,blur=blur)
        result,rings=attach(m,v,t)
        if detect(result.xyz,result.faces)[0]:
            raise ValueError('Shin join crosses the old surface')
        return result,dict(log,offsets=[offsets[i] for i in indices],joins=rings)
    names=', '.join(guide['frames'][i]['name'] for i in indices)
    shin=publish(token,'shin','Leg subset',
                'The lower legs use '+names+'. All body cameras count towards cost.',cfg,process)
    _,c,_,_=sensor_grid(series,n,amount)
    feet=toes(shin,c[0])
    return dict(upper=token,shin=shin,feet=feet,settings=cfg)


def sweep(series,token,strengths=(.75,1.)):
    """Find which view causes a crease before a costly hand or face rebuild."""
    from h3_closure import read_mesh
    row=read_build(HOME,token)
    n=row['closure']['index']
    if [f['name'] for f in row['frames'][:n]]!=['Front','L 45','R 45','Rear','Right','Left']:
        raise ValueError('Use the balanced six-camera comparison')
    model=read_mesh(HOME,row)
    results=[]
    for amount in strengths:
        fields,_,_,_=sensors(series,row,n,amount,True,model)
        full=list(range(6))
        runs=[(list(idx),1.,True) for idx in (full,(0,1,2,3),(0,1,2,3,4),(0,1,2,3,5),(0,3,4,5),(0,1,2,4,5))]
        runs.extend((full,g,o) for g,o in [(1.,False),(.5,True),(.15,True),(.03,True),(.10,False),(0.,True)])
        for indices,rear,outline in runs:
            _,_,log=trial(fields,indices,rear=rear,outline=outline)
            results.append(dict(amount=amount,indices=indices,rear=rear,outline=outline,**log))
            print(amount,indices,rear,outline,log['folds'],[round(r['slopeMm'],1) for r in log['floor']])
    return results
