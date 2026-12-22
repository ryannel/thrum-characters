"""Remove sampled width ripples before committing either hand.

Work on the isolated hand grid, after the two local predictions. Normal
jumps and silhouette changes are diagnostics. They cannot establish
that an occluded finger has the correct thickness.
"""
from dataclasses import replace
import numpy as np
from h3_closure import (HOME,HERE,read_build,read_mesh,digest,normal_fit,surface)
from h3_clearance import clear
from h3_palm import Sensor,ease,patch
from h3_patch import publish
from depth.rays import face_geometry


def local(m,frame):
    sensor=Sensor(frame)
    xyz=m.xyz
    p=sensor.camera.project(xyz)[:,:2]
    band=np.zeros(len(p))
    for elbow,base in ((8,21),(7,42)):
        wrist=sensor.xy[base+20]
        axis=wrist-sensor.xy[elbow]
        extent=axis@axis
        if extent<(.08*sensor.camera.scale)**2:
            raise ValueError('Foreshortened arm')
        a=(p-wrist)@axis/extent
        b=(p-wrist)@np.array([-axis[1],axis[0]])/extent
        band=np.maximum(band,ease((a+.42)/.35)*ease((1.27-a)/.19)*ease((.58-abs(b))/.2))
    ids,tri=patch(m.faces,band)
    return ids,tri,band[ids]


def filters(v,faces,band,*,rounds,scale):
    """Tangential redistribution and a limited update in the camera plane."""
    if not (1<=rounds<=140 and 0<=scale<=1):
        raise ValueError('Check number of passes or movement fraction')
    graph=surface.average(faces,len(v))
    q=v.copy()
    for _ in range(rounds):
        smooth=graph@q-q
        q+=.48*band[:,None]*smooth
    # Subtract the broad change to avoid shrinking each finger. Its
    # cross-section can be only a few hand-grid pitches across.
    bias=q-v
    for _ in range(2*rounds):
        bias+=.46*(graph@bias-bias)
    delta=q-v-bias*band[:,None]
    delta[:,:2]*=scale
    return delta


def jitter(v,t,band):
    """Summarise the high-frequency variation in vertex normals."""
    graph=surface.average(t,len(v))
    n=surface.normals(v,t)
    q=n.copy()
    for _ in range(12):
        q+=.48*(graph@q-q)
    q/=np.maximum(1e-8,np.linalg.norm(q,axis=1)[:,None])
    dot=np.einsum('ij,ij->i',q,n)
    _,area=face_geometry(v,t)
    mass=np.bincount(t.ravel(),np.repeat(area,3))
    def rms(mask):
        select=mask&(band>.95)
        if not select.any():
            raise ValueError('Insufficient hand support')
        a=np.degrees(np.arccos(np.clip(dot[select],-1.,1.)))
        return round(float(np.sqrt(np.average(a*a,weights=mass[select]))),4)
    return dict(front=rms(q[:,2]>.55),rim=rms(abs(q[:,2])<.32),rear=rms(q[:,2]<-.55))


def reshape(m,record,**cfg):
    ids,tri,band=local(m,record['frames'][0])
    v=m.xyz[ids]
    proposal=filters(v,tri,band,**cfg)
    moved=normal_fit.guarded_update(v,tri,proposal)
    if np.any(moved[band==0]!=v[band==0]):
        raise ValueError('Changed hand patch boundary')
    candidate=m.xyz.copy()
    candidate[ids]=moved
    log={}
    valid=clear(m.xyz,m.faces,candidate,tag='hands',log=log).astype(float)
    xyz=valid[ids]
    log.update(before=jitter(v,tri,band),after=jitter(xyz,tri,band),
             maxMm=float(np.linalg.norm(xyz-v,axis=1).max()*1000.))
    print('hand edges',log['before'],log['after'],log['maxMm'],flush=True)
    return replace(m,xyz=valid),log


def build(token,**options):
    config=dict(params=options,code={p:digest(HERE/('h3_'+p+'.py')) for p in
                                     ('hand_edges','clearance','patch','palm')})
    return publish(token,'handEdges','Hand edges',
        'The edge correction changes only the hands and wrist join. Thickness is estimated.',
        config,lambda m,row:reshape(m,row,**options))
