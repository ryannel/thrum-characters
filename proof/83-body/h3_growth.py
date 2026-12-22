"""Grow a connected sheet. Fit one view at a time after the chosen calibration.

Save the as-yet invisible scaffold outside the review GLB. The first export
is a hollow. A final step can append the unobserved remainder, with those
points identified as inferred wherever they lack supporting observations.
"""
from dataclasses import replace
import time
import numpy as np
from h3_closure import (HOME, HERE, Camera, Surface, Cache, key, read, read_build,
                        digest, observations)
from h3_ordered import signature, witness, guard
from h3_opening import first, commit, select
from h3_transverse import detect
from h3_realign import anchors, alignment, pose, PAIRS
from h3_distal import Hands
from h3_reveal import show
import h3_fair
import h3_dorsal


def code(prefix=False):
    files=['h3_growth','h3_opening','h3_dome','h3_distal','h3_wrist','h3_clearance',
           'h3_palm','h3_face_fit','h3_realign','h3_patch','h3_refine','h3_motion',
           'h3_intersections']
    if not prefix:
        files+=['h3_advance','h3_fair','h3_dorsal']
    from h3_intersections import sources
    return key(dict(head=signature(),contacts=sources(),
                    body={name:digest(HERE/(name+'.py')) for name in files}))


def store(folder,solid,idx):
    if not np.array_equal(solid.xyz,solid.xyz.astype('f')):
        raise ValueError('Round the candidate to GLB precision before measuring')
    vertices,faces=idx
    if not np.array_equal(faces,np.arange(len(faces))):
        raise ValueError('Missing canonical face order')
    np.savez(folder/'sheet.npz',xyz=solid.xyz.astype('f'),triangles=solid.faces,
             prior=solid.prior,order=vertices,count=len(faces))


def restore(folder):
    with np.load(folder/'sheet.npz',allow_pickle=False) as arrays:
        m=Surface(arrays['xyz'].astype(float),arrays['triangles'],arrays['prior'])
        return m,arrays['order'],int(arrays['count'])


def start(cache,raw,measurement,frame,span,hands,options,*,pitch=.0035):
    """Fingerprint the front alone for reuse across all orders."""
    meta=dict(photo=raw.record(),code=code(True),job=frame['job'],span=span,
              options=options,pitch=pitch,native=read(HERE/'h3-sensors.json')[frame['job']])
    def build(out):
        m,process=first(raw,measurement,frame,span,hands,pitch=pitch)
        m,p,idx=commit(m,raw)
        t=p.topology()
        if t['components']!=1 or not t['boundaryEdges'] or t['nonmanifoldEdges']:
            raise ValueError('The hollow must be connected and open')
        store(out,m,idx)
        return dict(camera=raw.camera.record(),alignment=None,fit=process,
                    topology=t,proof=witness(p,[frame]))
    return cache.stage("Hollow "+raw.name,meta,build)


def input_data(series,home=HOME):
    raw,working=observations(home,series,read(HERE/'h3-turns.json')['files'])
    row=read_build(home,series['builds'][raw[0].name])
    if not series['held'] or len(working)<2 or len(working)+len(series['held'])!=len(raw):
        raise ValueError('Require at least one incoming image and separate checks')
    first_job=series['order'][0]
    hands=Hands(working[0],pose(first_job,series['options'].get('factor',1)),factor=6)
    return raw,working,row,hands


def incoming(cache,history,prefix,view,image,job,xyz,hands,recipe,signature):
    """Update an unexposed patch. Persist the new ordering before the next view."""
    parent,prior=history[-1]
    obs={name:getattr(image,name) for name in ('domain','z','valid','normal')}
    from h3_reveal import digest_array
    deps=dict(parent=parent.name,code=signature,job=job,photo=view.record(),recipe=recipe,
              working={name:digest_array(a) for name,a in obs.items()},
              targets=read(HERE/'h3-turns.json')['files'][job]['fields.npz'])
    def solve(out):
        solid,vertices,count=restore(parent)
        part,idx=select(solid,np.arange(count,dtype='i'),vertices)
        pixels=pose(job)[PAIRS,:2]
        current,sensor,report=alignment(prefix[0],part,view,image,xyz,pixels,
                                        spans=recipe['spans'])
        method=recipe['method']
        fit={}
        if method=='rear':
            solid,fit['depth']=h3_dorsal.advance(solid,idx,prefix,sensor,hand=hands,**recipe['fit'])
        elif method=='votes':
            solid,fit['coverage']=h3_fair.advance(solid,idx,prefix,sensor,**recipe['fit'])
        elif method!='observe':
            raise ValueError('Unknown fitting method')
        if recipe.get('gradient'):
            import h3_gradient
            solid,fit['gradient']=h3_gradient.advance(solid,idx,prefix,sensor,hand=hands,**recipe['gradient'])
        solid,part,idx=commit(solid,current,idx)
        if detect(solid.xyz,solid.faces)[0]:
            raise ValueError('A transverse contact survived the step')
        store(out,solid,idx)
        proof=witness(part,[dict(name=v.name,shape=list(v.z.shape),camera=v.camera.record())
                            for v in [*prefix,current]])
        guard(prior['proof'],proof)
        return dict(camera=current.camera.record(),alignment=report,fit=fit,topology=part.topology(),
                    proof=proof)
    return cache.stage("Add "+view.name,deps,solve)


def grow(cache,series,recipe):
    begin=time.monotonic()
    views,images,row,hands=input_data(series,cache.home)
    span=row['span']
    front=start(cache,views[0],images[0],row['frames'][0],span,hands,series['options'],
                pitch=recipe['pitch'])
    if recipe.get('calibrate'):
        from h3_landmarks import calibrate
        front=calibrate(cache,front,row,views[0],recipe['calibrate'])
    xyz=anchors(series,views[0],span)
    history=[front]
    version=key([code(),digest(HERE/'h3_gradient.py')])
    for i in range(1,len(images)):
        frame=row['frames'][i]
        rule=recipe['rear'] if frame['target']==[180,0] else recipe['angle']
        folder,result=incoming(cache,history,views[:i],views[i],images[i],
                                frame['job'],xyz,hands,rule,version)
        guard(history[-1][1]['proof'],result['proof'])
        views[i]=replace(views[i],camera=Camera(**result['camera']))
        history.append((folder,result))
        print('Accepted',i+1,views[i].name,cache.trace[-1]['state'],result['topology']['triangles'],
              'triangles',round(time.monotonic()-begin,1),'seconds',flush=True)
    return views,history


def present(cache,series,views,history,profile,label,recipe):
    if len(history)!=len(series['order']):
        raise ValueError('The review requires every fitted exposure')
    results=[]
    previous=None
    trial=dict(recipe=recipe,stages=[f.name for f,_ in history])
    for i,(folder,meta) in enumerate(history):
        m,order,n=restore(folder)
        source=series['builds'][views[i].name]
        previous=show(cache,m,views,source,trial,profile,label,previous,
                      sealed=i+1==len(history),registration=meta['alignment'],prepared=(order,n))
        if previous[2]!=meta['proof']:
            raise ValueError('The GLB does not preserve the accepted cameras')
        results.append(previous[0])
    return results
