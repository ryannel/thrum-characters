"""Fast, immutable camera checks while iterating on a single neutral sculpt.

All results are in the original sensor frame. This reduced grid is for
search only. Use the original maps for the release comparison.
"""
from pathlib import Path
import cv2
import numpy as np
from run_pair import CACHE, read, save, inputs, decoded, unpack
from joining import exposures, use_calibration
from third import ORDER, lens
from base import unit
from depth.section import raster_camera
from depth.shell.outline import constraints
from depth.shell.surface import normals
from depth.shell.match import raster_normals
from depth.inspection import angle
from depth.registration import distance
from banana import sha


def plates(s,cal='optic1'):
    from bearing import initial_cameras, calibrated
    data=read(CACHE/(cal+'-calibration.json'))
    overrides = data.get("overrides", {})
    card=dict(used=ORDER,cameras=initial_cameras(s, ORDER, overrides),
              sheet=s.raw["inputs"]["sheet"],overrides=overrides)
    images=use_calibration(s,list(exposures(s,card)),data)
    if 'range' in data:
        from dataclasses import replace
        for i,e in enumerate(images):
            p=data['range'][e.name]
            raw=decoded(s,e.name)['raw']
            measured=np.where(e.valid,raw,e.z)
            images[i]=replace(e,z=calibrated(measured, p).astype('f'))
    return images


def from_viewer(s,card):
    if s.raw['inputs']['sheet']!=card['sheet']:
        raise ValueError('Different source sheet')
    q,t,_=unpack(card)
    v=lens(card['cameras']['front']).unproject(q)
    return np.float32(v),np.int32(t)


def quantile(data):
    if not len(data):
        return None
    return np.percentile(data,[50,95]).round(4).tolist()


def band(a,b,mask,pitch,scale):
    """High frequency shape read back in model units, before any relighting."""
    sigma=scale/pitch
    def high(v):
        return v-cv2.GaussianBlur(np.float32(v),(0,0),sigma)
    border=round(2.5*sigma)
    ok=cv2.erode(np.uint8(mask),np.ones((2*border+1,2*border+1),'uint8'))>0
    x=high(a)[ok]
    y=high(b)[ok]
    if not len(x):
        return None
    def mags(x):return np.linalg.norm(x,axis=1)
    gain=float(np.sum(x*y)/(np.sum(x*x)+1.e-9))
    equal=np.sqrt(np.sum(x*x)*np.sum(y*y))
    return dict(count=len(x),target=quantile(mags(x)),actual=quantile(mags(y)),
                diff=quantile(mags(x-y)),gain=gain,cosine=float(np.sum(x*y)/(equal+1.e-9)))


def scan_one(e,span,v,t,n,*,fraction=.0065,exterior_only=False):
    cam,domain,sdf,z,target,valid,ratio=constraints(e,span*fraction)
    measured,hit,depth=raster_normals(cam,domain.shape[::-1],v,t,n,exterior_only=exterior_only)
    mask=domain & hit & (valid>.8)
    ngood=mask & (target[:,:,2]>.01)
    edge=hit & (cv2.erode(np.uint8(hit),np.ones((3,3),'uint8'))==0)
    border=domain & (cv2.erode(np.uint8(domain),np.ones((3,3),'uint8'))==0)
    near=distance(hit)
    covered=mask.sum()/max(1,(domain & (valid>.8)).sum())
    d=depth[mask]-z[mask]
    err=angle(target,measured)
    # Bidirectional support. Missing and excess pixels always cost one
    # full disagreement, even when a silhouette narrows to nothing.
    angular=np.minimum(err[ngood]/90.,1.)
    missing=int((domain & ~hit).sum())
    spill=int((hit & ~domain).sum())
    cost=float((angular.sum()+missing+spill)/max(1,ngood.sum()+missing+spill))
    return dict(size=domain.shape[:2][::-1],source=int(domain.sum()),
                missing=missing,outside=spill,coverage=float(covered),
                contour=quantile(np.abs(np.r_[sdf[edge],near[border]])/cam.scale),
                depth=quantile(abs(d)),bias=float(np.median(d)),
                normal=quantile(err[ngood]),cost=cost,
                detail=[band(target,measured,ngood,1./cam.scale,k*span) for k in (.018,.049)])


def scan(s,images,v,t,log=True,*,exterior_only=False):
    n=normals(v,t)
    stats={}
    for e in images:
        record=scan_one(e,s.fixture.span,v,t,n,exterior_only=exterior_only)
        stats[e.name]=record
        if log:
            print(e.name, *(round(a,2) for a in [100.*record['cost'],100.*record['coverage'],
                      *record['depth'],*record['normal'],*record['contour'],
                      *[f[k] for f in record['detail'] for k in ('gain','cosine')]]),flush=True)
    return stats


def note(s,images,card,path):
    record=dict(sheet=card['sheet'],mesh=card['key'],cameras=card['cameras'],
                viewOrder=card['used'],source={e.name:s.raw['views'][e.name]['pack'] for e in images})
    if any(e.camera.record()!=card['cameras'][e.name] for e in images):
        raise ValueError('Camera changes between candidates are prohibited')
    v,t=from_viewer(s,card)
    record['exteriorOnly']=card.get('exteriorOnly',False)
    record['views']=scan(s,images,v,t,exterior_only=record['exteriorOnly'])
    save(path,record)
    return record


def with_tone(s,images):
    """Add the matching unlit sheet pixel values to diagnose ambiguous relief."""
    from dataclasses import replace
    return [replace(e,luminance=np.asarray(s.source(e.name).convert("L"))) for e in images]

