"""Score matching windows in the excluded photographs.

These small windows select rays, not anatomical labels. In profile a hand
can cover a thigh and a far-side foot may be entirely hidden. No per-mesh
alignment and no landmark from these views is used by the fit.
"""
from dataclasses import replace
import numpy as np
from h3_closure import (HOME, HERE, Camera, read_build, read_mesh, read_photo,
                        read, LIMIT, on_grid)
from h3_hold import common
from depth.rays import face_geometry


def windows(photo):
    j=photo.joints
    h,w=photo.view.z.shape
    scale=photo.view.camera.scale
    y,x=np.ogrid[:h,:w]
    def around(ids,pad,rise=0.,below=0.):
        p=j[ids]
        # Include only reasonably confident detections in each rectangle.
        p=p[p[:,2]>.35,:2]
        if len(p)<2:
            return np.zeros((h,w),bool)
        x0,y0=p.min(0)-scale*np.array([pad,pad+rise])
        x1,y1=p.max(0)+scale*np.array([pad,pad+below])
        return (y>=y0)&(y<=y1)&(x>=x0)&(x<=x1)
    return dict(face=around(slice(0,5),.05,.08,.04),
                hands=around(slice(21,42),.023)|around(slice(42,63),.023),
                feet=around([13,15,16,17],.035)|around([14,18,19,20],.035))


def samples(photo,windows,mesh,normals):
    v=photo.view
    c=v.camera
    hit,z=on_grid(c,mesh,v.z.shape)
    actual=hit>=0
    valid=v.valid
    visible=valid&actual
    angles=np.full(actual.shape,180.,'f')
    dot=np.einsum("ij,ij->i",normals[hit[visible]]@c.R.T,v.normal[visible])
    angles[visible]=np.degrees(np.arccos(np.clip(dot,-1.,1.)))
    good=visible&(np.abs(z-v.z)<=LIMIT)
    results={}
    for name,region in windows.items():
        obs=region&valid
        total=int(obs.sum())
        if total<100:
            continue
        overlap=np.sum(region&actual&v.foreground)/np.sum(region&(actual|v.foreground))
        results[name]=[float(overlap),float(np.sum(good&region)/total),float(np.sum((angles<25.)&obs)/total)]
    return results


def compare(candidates,home=HOME):
    rows={name:read_build(home,k) for name,k in candidates.items()}
    capture=common(next(iter(rows.values())))
    if any(common(row)!=capture for row in rows.values()):
        raise ValueError("Check images differ between trials")
    pins=read(HERE/'h3-turns.json')['files']
    photos=[]
    for f in capture['frames']:
        photo=read_photo(f['job'],pins,capture['span'],f['name'])
        sensor=replace(photo.view,camera=Camera(**f['camera']))
        if any(f[k]!=value for k,value in sensor.record().items()):
            raise ValueError("Unrecognised check photo")
        p=replace(photo,view=sensor)
        photos.append((p,windows(p)))
    out={}
    for name,row in rows.items():
        model=read_mesh(home,row)
        normal,_=face_geometry(model.xyz,model.faces)
        scores=[samples(p,regions,model,normal) for p,regions in photos]
        values={}
        for region in ('face','hands','feet'):
            views=[s[region] for s in scores if region in s]
            if not views:
                raise ValueError("Check detections in the unused views")
            values[region]=dict(measured=len(views),average=np.round(np.mean(views,axis=0),6).tolist())
        out[name]=dict(regions=values,views=scores)
    return out
