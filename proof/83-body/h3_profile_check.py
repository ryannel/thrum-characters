"""One matched profile test, including the opposite side left out of short fits.

Calibrate exclusively against the front landmarks, before the comparison.
Never register a photograph to the surface it scores. A profile seen in the
fit is marked as a fit even though its check projection is fixed separately.
"""
import numpy as np
from h3_closure import (HOME,HERE,read_build,read_mesh,read_photo,read,checks,LIMIT,
                        Cache,encode,atomic,digest,key,on_grid)
from h3_cameras import initialise,prepare_front
from h3_proportions import profile
from h3_sequence import frames_for


def camera_set(series):
    row=read_build(HOME,series['builds']['Front'])
    by_name={f['name']:f for f in row['frames']}
    files=read(HERE/'h3-turns.json')['files']
    def fetch(name):
        f=by_name[name]
        return read_photo(f['job'],files,row['span'],name,factor=f['shape'][0]//1023)
    front=prepare_front(fetch('Front'))
    if front.view.camera.record()!=by_name['Front']['camera']:
        raise ValueError('Different front calibration')
    result=[initialise(front,fetch(name)) for name in ('Left','Right','Check 3 · Left')]
    if len({r.meta['job'] for r in result})!=3:
        raise ValueError('Profile inputs overlap')
    if result[-1].view.camera.record()!=by_name['Check 3 · Left']['camera']:
        raise ValueError('Camera differs from the original independent check')
    return result,front.meta['job'],files,row['span']


def fit_profile(obs,model):
    """Use one subject-height scale and one vertical band per photograph."""
    ref=obs.foreground
    hit,_=on_grid(obs.camera,model,ref.shape)
    sign=-1 if obs.name=='Right' else 1
    ref=ref[:,::sign]
    source=profile(ref,ref)
    estimate=profile((hit>=0)[:,::sign],ref)
    if not source or not estimate:
        raise ValueError('A profile is incomplete')
    return dict(reference=source,mesh=estimate)


def lean(photo):
    """Sensitivity to a horizontal drift along the shoulder-to-hip line.

    The line includes posture and uncertainty in joint detections. Never
    deform the mesh or recalibrate a camera to improve this diagnostic.
    """
    v=photo.view
    sign=-1 if v.name=='Right' else 1
    b=v.foreground[:,::sign]
    joints=photo.joints[[5,6,11,12]]
    start=joints[:2,:2].mean(0)
    delta=joints[2:,:2].mean(0)-start
    if delta[1]<.2*len(b) or np.min(joints[:,2])<.45:
        raise ValueError('Insufficient torso landmarks')
    slope=float(sign*delta[0]/delta[1])
    y=np.where(b)[0]
    height=np.ptp(y)+1
    rows=np.arange(len(b))
    a=(rows-y.min())/height
    high=(a>.225)&(a<.325)
    low=(a>.335)&(a<.40)
    edge=b.argmax(1)-slope*(rows-start[1])
    distance=np.median(edge[low])-np.percentile(edge[high],10)
    return dict(name=v.name,axisDegrees=round(float(np.degrees(np.arctan(slope))),3),
                original=profile(b,b)['extended'],corrected=round(float(distance/height),5))


def compare(series,candidates,*,check=False):
    photos,front,files,span=camera_set(series)
    cache=Cache(HOME,False)
    frames=frames_for(cache,photos,span)
    views=[p.view for p in photos]
    calibration=key(dict(photos=frames,front=front,scale=span))
    result={}
    for label,token in candidates.items():
        row=read_build(HOME,token)
        model=read_mesh(HOME,row)
        used={row['inputs'][f['job']] for f in row['frames'] if f['used']}
        if row['span']!=span or files[front]['image.png'] not in used:
            raise ValueError('Wrong design or scale')
        roles=[files[f['job']]['image.png'] in used for f in frames]
        if roles[-1]:
            raise ValueError('The independent profile entered the fit')
        def run(out):
            return dict(scores=checks.measure(model,views,LIMIT),
                        distances=[fit_profile(v,model) for v in views])
        if check:
            report=run(None)
        else:
            _,report=cache.stage('Profile transfer',dict(glb=row['glb'],cal=calibration,
                solver=[digest(HERE/name) for name in ('h3_proportions.py','h3_profile_check.py','h3_profile.py')]),run)
        copy={k:v for k,v in row.items() if k not in ('closure','sequence','diagnostic','parent')}
        copy.update(subject='orla-bilateral',title='Orla · Profile checks',label=label,
            stage='side-'+key([token,label])[:16],registration=calibration,calibration=calibration,
            trial=token,frames=[dict(f,used=fit) for f,fit in zip(frames,roles,strict=True)],
            inputs={f['job']:files[f['job']]['image.png'] for f in frames},
            stats=dict(row['stats'],views=report['scores']),source='Profile check',
            decision='Asterisks mark photographs excluded from fitting. Landmarks set these cameras from the front. Predicted depth origins remain uncertain.',
            note='Fit order · '+' → '.join(f['name'] for f in row['frames'] if f['used']))
        alias=key(copy)
        entry=dict({k:copy[k] for k in ('subject','title','task','stage','label','registration','calibration')},key=alias)
        path=HOME/'review/catalog'/(alias+'.json')
        if check:
            if read_build(HOME,alias)!=copy or read(path)!=entry:
                raise ValueError('The profile comparison has changed')
        else:
            cache.blob(encode(copy),'json')
            atomic(path,encode(entry))
        result[label]=dict(alias=alias,fit=roles,distances=report['distances'],
                           iou=[report['scores'][v.name]['iou'] for v in views])
    return result
