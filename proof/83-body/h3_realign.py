"""Register only the incoming exposure against the last committed hollow."""
from dataclasses import replace
import numpy as np
from h3_closure import key
from h3_cameras import centres, PAIRS, residuals, Reading, DIM, RAW
from h3_sequence import angle
from depth import registration
from sculpt.sequence import complete, compare


def pose(job, factor=1):
    with np.load(RAW/job/'fields.npz',allow_pickle=False) as t:
        p=t['pose'].astype(float)*np.array([*DIM,1.])
    p[:,:2]=(p[:,:2]+.5)*factor-.5
    return p


def ceiling(overlap):
    """Fixed triangles outside the new photo cannot be removed by additions."""
    return overlap['inside']/(overlap['inside']+overlap['outside'])


def alignment(first, previous, view, image, xyz, pixels, *, spans=(.70,)):
    """Screen the head registration with immutable overlap and joint distances."""
    if image.name!=view.name or view.camera.record()!=image.camera.record():
        raise ValueError('Expected paired measurements of one incoming camera')
    z,n=complete(replace(view,valid=image.valid,z=image.z,normal=image.normal))
    q=first.camera.project(previous.xyz)
    mesh=(q,previous.faces,np.uint8(np.clip(previous.axes()*[-127.5,127.5,127.5]+127.5,0,255)))
    def score(c):
        prior=compare(replace(view,camera=c),previous)
        return dict(iou=prior['iou'],cap=ceiling(prior),angle=angle(c),
                    joints=residuals(c,xyz,pixels),medianMm=prior['depthMedianMm'])
    base=score(view.camera)
    history=[]
    best=view.camera
    value=base['iou']+base['cap']
    for span in spans:
        try:
            candidate,trace=registration.align(first.camera,mesh,view.camera,view.foreground,n,z,span,
                passes=(.023,.012,.007),no=.38,range_sigma=.04,boundary=.015,angle=4.,
                upper=.04,free=.025,peak=.022,prior=2.)
        except ValueError as exc:
            if "Insufficient independent overlap" not in str(exc):
                raise
            history.append(dict(span=span,reason=str(exc)))
            continue
        post=score(candidate)
        p=np.asarray(trace[-1]['params'])
        reason='eligible'
        if np.linalg.norm(p[:3])>5. or abs(np.exp(p[3])-1.)>.04:
            reason='rotation or scale limit'
        elif np.linalg.norm(p[4:6])*span>.04 or abs(p[6])*span>.07:
            reason='translation limit'
        elif post['joints']['median']>base['joints']['median']+3:
            reason='joint drift'
        elif post['iou']<base['iou'] or post['cap']<base['cap']:
            reason='worse fixed overlap'
        elif post['iou']+post['cap']>value:
            best=candidate
            value=post['iou']+post['cap']
        history.append(dict(span=span,reason=reason,proposal=post,params=p.tolist()))
    info=dict(start=base,candidates=history,chosen=score(best),accepted=best is not view.camera)
    return replace(view,camera=best),replace(image,camera=best),info


def anchors(series,first,span):
    p=pose(series['order'][0],series['options'].get('factor',1))
    return centres(Reading(first,None,p,dict(span=span)))


def registration_record(base,views):
    """Build matching viewer metadata after the chronological solve."""
    frames=[]
    for f,v in zip(base['frames'],views,strict=True):
        if f['name']!=v.name or any(f[k]!=value for k,value in v.record().items() if k!='camera'):
            raise ValueError('Changing a camera must not change its observations')
        if f['name'] in base['sequence']['control'] and v.camera.record()!=f['camera']:
            raise ValueError('A held camera cannot be changed')
        frames.append(dict(f,camera=v.camera.record(),angle=angle(v.camera),bias=float(v.camera.offset[2])))
    return dict(base,frames=frames,registration=key([v.record() for v in views]),
                calibration=key([{k:v for k,v in f.items() if k!='used'} for f in frames]))
