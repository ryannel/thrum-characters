"""Calibrate with several photos, then lock a hollow and add one view at a time.

This is a distinct control for h3_locks. Every input to the joint guide
counts towards cost even at the first open frame. No check may supply it.
"""
import numpy as np
from h3_closure import (HOME,HERE,Cache,read_build,read_mesh,read,encode,atomic,key,digest,
                        normal_fit,surface)
from h3_growth import input_data,commit,show
from h3_motion import adjusted,OPTIONS,joints
from h3_advance import retreat,feather
from h3_transverse import detect
from h3_lock_audit import verify
import h3_gradient
import h3_palm
import h3_face_fit
from h3_locks import RUN,fingerprint,base


class Protected:
    """Keep local camera fits out of the parallel body gradient."""
    def __init__(self,hand,legs):
        self.hand=hand
        self.legs=legs

    def weight(self,v):
        hand=self.hand.weight(v)
        return np.maximum(hand,v[:,1]<=-.53) if self.legs else hand


def same_guides(series,row,guide,n):
    if (guide['closure']['index']!=n or n>len(series['order']) or
            [f['job'] for f in guide['frames'] if f['used']]!=series['order'][:n] or
            any(f['used'] for f in guide['frames'][n:])):
        raise ValueError('Mismatch in calibration exposures')
    for f,g in zip(row['frames'][:n],guide['frames'][:n],strict=True):
        if dict(f,used=True)!=g or guide['inputs'][g['job']]!=row['inputs'][f['job']]:
            raise ValueError('Different input or camera in joint guide')
    if set(series['held']).intersection(series['order']):
        raise ValueError('Check photographs cannot appear in the model')


def palm(model,index,views,frames):
    """Apply the established two-sided hand solver only when Rear arrives."""
    trial,result=h3_palm.hands(model,dict(frames=frames),protect='surface')
    fixed=np.zeros(len(model.xyz),bool)
    fixed[index[0]]=1
    fade=(~fixed).astype('f')
    graph=surface.average(model.faces,len(fade))
    for _ in range(7):
        fade=np.minimum(fade,graph@fade)
    move=(trial.xyz-model.xyz)*fade[:,None]
    proposed=normal_fit.guarded_update(model.xyz,model.faces,move)
    sensors=[(o.name,o.camera,o.z.shape) for o in views]
    m,log=retreat(model,proposed,sensors,fixed,scale=.009)
    return m,dict(hands=result,retreat=log,moved=int(np.any(model.xyz!=m.xyz,axis=1).sum()))


def soften(m,trial,index,prefix,width):
    """Make both the displacement and its slope approach zero at a lock."""
    fixed=np.zeros(len(m.xyz),bool)
    fixed[index[0]]=1
    change=trial.xyz-m.xyz
    if np.any(change[fixed]):
        raise ValueError('The proposal already moved a committed vertex')
    border=np.zeros(len(fixed),bool)
    border[m.faces[fixed[m.faces].any(axis=1)].ravel()]=1
    if not np.any(change[border]):
        return trial,dict(tapered=0)
    taper=feather(m,change,border,width)
    move=change*taper[:,None]
    target=normal_fit.guarded_update(m.xyz,m.faces,move)
    sensors=[(o.name,o.camera,o.z.shape) for o in prefix]
    actual,trace=retreat(m,target,sensors,fixed,scale=width)
    return actual,dict(tapered=int((np.any(change!=0.,axis=1)&(taper<1.)).sum()),retreat=trace)


def solve(series,token,n,label,recipe):
    cache=Cache(HOME,False)
    guide=read_build(HOME,token)
    views,images,row,hand=input_data(series)
    same_guides(series,row,guide,n)
    if recipe.get('local') and 'shin' not in guide['settings']:
        raise ValueError('Missing local leg calibration')
    protected=Protected(hand,recipe.get('local'))
    m=read_mesh(HOME,guide)
    fields=read(HERE/'h3-turns.json')['files']
    world,radius,targets=joints(series,images,fields)
    images,_=adjusted(images,world,radius,targets,OPTIONS['elbows'])
    prior=None
    index=None
    names=', '.join(v.name for v in views[:n])
    intro='Joint shape calibration uses '+names+' before the first lock.'
    trial=dict(recipe=recipe,preflight=intro,guide=token,inputs=series['order'][:n],
               code=key([fingerprint(),digest(HERE/'h3_calibrated.py')]))
    ids=[]
    trace=[]
    for i,image in enumerate(images):
        before=m.xyz
        log={}
        if i==0:
            if recipe.get('face'):
                m,log['face']=h3_face_fit.apply(m,row,**recipe['face'])
        else:
            if recipe.get('gradient'):
                trial_mesh,log['normal']=h3_gradient.advance(m,index,views[:i],image,hand=protected,**recipe['gradient'])
                if recipe.get('taper'):
                    trial_mesh,log['edge']=soften(m,trial_mesh,index,views[:i],recipe['taper'])
                m=trial_mesh
            if image.name=='Rear' and recipe.get('palm'):
                m,log['hands']=palm(m,index,views[:i],row['frames'][:i+1])
        if detect(m.xyz,m.faces)[0]:
            raise ValueError('New intersection')
        if index is not None and not np.array_equal(m.xyz[index[0]],before[index[0]]):
            raise ValueError('Lost earlier coordinates')
        delta=np.linalg.norm(m.xyz-before,axis=1)
        log.update(moved=int((delta>0).sum()),maximumMm=float(1e3*delta.max()))
        trace.append(log)
        print(image.name,log['moved'],'moved, maximum',round(log['maximumMm'],2),'mm')
        m,part,index=commit(m,views[i],index)
        prior=show(cache,m,views,series['builds'][image.name],trial,'joint-lock',label,prior,
                   sealed=i+1==len(images),prepared=(index[0],len(index[1])))
        ids.append(prior[0])
    proof=verify(ids)
    return dict(trial=trial,builds=ids,trace=trace,proof=proof,scores=[base.score(t) for t in ids])
