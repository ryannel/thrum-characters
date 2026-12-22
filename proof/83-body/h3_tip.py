"""Silhouette-only control. Fit the front toe edge without using range."""
from dataclasses import replace
import numpy as np
from h3_forefoot import front,patch,clear,digest,Surface,HERE,publish,detect,sources,normal_fit,ease
from h3_closure import field,outline


def seating(surface,record,cam,passes=6):
    sensor=front(record)
    y=int(sensor.xy[[15,16,18,19],1].min()-.16*cam.scale)
    domain=sensor.mask[y:]
    view=field.Exposure('Front',cam.resample(1.,origin=(0,y)),domain,
                        np.zeros(domain.shape,'f'),np.zeros((*domain.shape,3),'f'),np.zeros_like(domain))
    v,t=surface.xyz,surface.faces
    w=ease((-.68-v[:,1])/.06)*ease((v[:,2]+.025)/.07)
    ids,faces=patch(t,w)
    a=v[ids].astype('f')
    trial=outline.fit_outline(a,faces,[view],.105,.0017,passes=passes,smooth=.043,bound=.04)
    trial=normal_fit.guarded_update(a,faces,(trial-a)*w[ids,None].astype('f'))
    safe=clear(a,faces,trial,tag='edge')
    moved=v.copy()
    moved[ids]=safe
    if detect(moved,t)[0] or np.any(moved[w==0]!=v[w==0]):
        raise ValueError("Check toe edge")
    return replace(surface,xyz=moved),dict(displacementMm=np.percentile(
        np.linalg.norm(safe-a,axis=1)*1e3,[50,95,100]).tolist())


def build(token,camera,**cfg):
    code={n:digest(HERE/(n+'.py')) for n in ('h3_forefoot','h3_tip','h3_patch','h3_clearance')}
    settings=dict(code=code,native=sources(),options=cfg,camera=camera.record())
    return publish(token,'tips','Front toe edge',
                   'Same front photograph. The outline contributes, without any extra sources of depth.',
                   settings,lambda m,r:seating(m,r,camera,**cfg))
