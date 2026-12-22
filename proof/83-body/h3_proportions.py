"""Measure silhouette preservation and test whether colour edges became ridges.

The dressed design and later H3 exploration remain separate sources. A change
between them can also reflect posture, framing and the outline of an outfit.
All silhouette distances below are fractions of the recorded subject height.
"""
from dataclasses import replace
from io import BytesIO
import numpy as np
from PIL import Image
from h3_closure import (HOME,HERE,read_build,read_mesh,read_photo,read,Camera,on_grid)
from h3_check_regions import face_geometry
from h3_metrics import boundary,angle
from h3_colour import pigment,broad
from h3_profile import projection
from form_fit import run

STATIONS={'chest':.304,'waist':.38,'hips':.48}


def widths(values,start,height):
    y=(np.arange(len(values))-start)/height
    out={}
    for name,q in STATIONS.items():
        local=values[np.abs(q-y)<=.006]/height
        local=local[np.isfinite(local)&(local>.07)&(local<.275)]
        out[name]=round(float(np.median(local)),5) if len(local)>=4 else None
    return out


def torso(mask,reference):
    """Measure just the central interval. Never include a hand in the span."""
    y,x=np.where(reference)
    if mask.shape!=reference.shape or len(y)==0:
        raise ValueError('Need matching foregrounds')
    height=int(np.ptp(y)+1)
    centre=.5*(x.min()+x.max())
    values=np.full(len(mask),np.nan)
    for k in range(len(mask)):
        for a,b in run(mask[k]):
            if a<centre<b:
                values[k]=b-a
                break
    return widths(values,y.min(),height)


def profile(mask,reference):
    """Retain the original study's band and also measure over a longer arc."""
    base=projection(mask,reference)
    if base is None:
        return None
    ys=np.nonzero(reference)[0]
    height=int(np.ptp(ys)+1)
    y=(np.arange(len(mask))-ys.min())/height
    upper=(y>.225)&(y<.325)
    lower=(y>.335)&(y<.40)
    if not mask[upper|lower].any(axis=1).all():
        return None
    edge=mask.argmax(1)
    distance=np.median(edge[lower])-np.percentile(edge[upper],10)
    return dict(original=base['projection'],extended=round(float(distance/height),5))


def dressed():
    from form_source import designs,h3
    from form_fit import FLOOR,HEIGHT,outline,silhouette
    spec,raw=designs.approved('orla')
    if spec['sha256']!=h3.DESIGN:
        raise ValueError('The signed Orla sheet changed')
    with Image.open(BytesIO(raw)) as im:
        panels={label:np.array(im.crop((round(i*im.width/4),0,round((i+1)*im.width/4),im.height))
                                  .convert('RGB')) for label,i in [('front',0),('side',2)]}
    contour=outline(panels)
    mask=silhouette(panels['side'])
    reference=np.zeros_like(mask)
    # Use the same height convention as the existing dressed outline fit.
    reference[int(FLOOR-HEIGHT):int(FLOOR),0]=True
    return dict(sheet=spec['sha256'],front=widths(2*contour[:,0],FLOOR-HEIGHT,HEIGHT),
                left=profile(mask,reference))


def observations(row):
    fields=read(HERE/'h3-turns.json')['files']
    for f in row['frames']:
        name=f['name']
        if name not in ('Front','Left','Right','Rear','L 45','R 45','Check 3 · Left'):
            continue
        p=read_photo(f['job'],fields,row['span'],name,factor=f['shape'][0]//1023)
        v=replace(p.view,camera=Camera(**f['camera']))
        if any(f[k]!=value for k,value in v.record().items()):
            raise ValueError('Camera or original observation changed')
        yield replace(p,view=v)


def chords(rgb,view):
    body=view.foreground
    y=np.where(body)[0]
    blue=pigment(rgb)&body
    rows=(np.arange(len(body))[:,None]-y.min())/(np.ptp(y)+1)
    for name,band in [('upper',(rows>.15)&(rows<.36)),('lower',(rows>.36)&(rows<.58))]:
        if not (blue&band).any():
            continue
        samples=[]
        boundary(view.normal,view.z,blue,body,name,band,samples=samples)
        if samples:
            _,_,i,j=samples[0]
            yield name,i,j


def residuals(i,j,reference,estimate):
    """Same pixels for every field. Chords adjacent to a seam are controls."""
    support=reference[2][i,j].all(axis=0)
    usable=estimate[2][i,j].all(axis=0)&support
    out=dict(eligible=int(support.sum()),measured=int(usable.sum()))
    if usable.sum()<30:
        return out
    def measure(x):
        z,n,_=x
        depth=z[i[:,usable],j[:,usable]]
        normal=n[i[:,usable],j[:,usable]]
        tilt=angle(normal[::2],normal[1::2])
        step=np.abs(depth[1::2]-depth[::2])
        median=lambda a:round(float(np.median(a)),3)
        return dict(edgeDeg=median(tilt[1]),nearDeg=median(tilt[[0,2]]),
                    edgeMm=median(step[1]*1000),nearMm=median(step[[0,2]]*1000),
                    tailDeg=round(float(np.percentile(tilt[1],90)),3))
    return dict(out,raw=measure(reference),surface=measure(estimate))


def evaluate(tokens,series,*,design=True):
    meshes={label:read_mesh(HOME,read_build(HOME,t)) for label,t in tokens.items()}
    row=read_build(HOME,series['builds']['Front'])
    result=dict(widths={},projection={},seams={},signed=dressed() if design else None)
    for p in observations(row):
        v=p.view
        f=v.name
        b=v.foreground
        edges=list(chords(p.rgb,v))
        if f=='Front':
            result['widths']['photo']=torso(b,b)
        direction=-1 if f=='Right' else 1
        ref=b[:,::direction]
        if f in ('Left','Right','Check 3 · Left'):
            result['projection'][f]={'photo':profile(ref,ref)}
        if not edges and f not in result['projection'] and f!='Front':
            continue
        source=v.z,v.normal,v.valid
        if edges:
            estimate=(*broad(p.rgb,v),v.valid)
            result['seams'][f]={region:{'filtered':residuals(i,j,source,estimate)}
                                for region,i,j in edges}
        for label,m in meshes.items():
            hit,z=on_grid(v.camera,m,b.shape)
            ok=hit>=0
            if f=='Front':
                result['widths'][label]=torso(ok,b)
            if f in result['projection']:
                result['projection'][f][label]=profile(ok[:,::direction],ref)
            if edges:
                normals,_=face_geometry(m.xyz,m.faces)
                projected=np.zeros_like(v.normal)
                projected[ok]=normals[hit[ok]]@v.camera.R.T
                for region,i,j in edges:
                    result['seams'][f][region][label]=residuals(i,j,source,(z,projected,ok))
    return result
