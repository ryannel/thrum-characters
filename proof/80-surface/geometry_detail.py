"""Paired raw and broad-scale geometric checks on identical rays. No solver masks."""
from pathlib import Path
import sys
import numpy as np
from run_pair import CACHE,save,read,Pair,unpack
from regions import cameras,areas,audit_pitch
from resolution import blur
from inspect_pair import render
from depth.inspection import stats,angle
from depth.rays import digest
from scan import directory


def quality(p,tag,key):
    cameras(p,tag)
    second=key!='front'
    cam,domain,pts=(p.c,p.domain,p.b) if second else (p.f,p.mask,p.a)
    card=read(CACHE/(tag+'-card.json'))
    mesh=unpack(card)
    hit,z,_,geo=render(cam,p.f,p.s.shape(key),*mesh,geom=True)
    visible=hit>=0
    normal=p.normalb if second else p.normala
    with np.load(p.s.native/(key+'.npz')) as data:
        valid=data['normalValid'] & domain
        measured=data['valid'] & domain
    raw=np.load(directory(p.s)/(key+'-decoded.npz'))['raw']
    use=visible & valid
    # Similarity at different scales and amount of fine angular variation.
    # Subtracting local normals is descriptive, not a reconstruction target.
    pitch=audit_pitch(p,key)
    sigma=pitch*p.span
    gt=blur(normal,valid,.012*sigma)
    sm=blur(geo,visible&domain,.012*sigma)
    metrics={'normal':angle(geo,normal),'broad':angle(sm,gt),
             'fine':angle(geo,blur(geo,visible&domain,.005*sigma)),
             'sourceFine':angle(normal,blur(normal,valid,.005*sigma)),
             'range':z-raw}
    result=dict(key=card['key'],camera=cam.record(),view=key,sheet=p.s.raw['inputs']['sheet'],regions={})
    masks=areas(pts,domain,pitch,p.span)
    for name,region in masks.items():
        data=dict(mask=digest(region),missed=int((region&~visible).sum()),count=int(region.sum()))
        data.update({field:stats(m[region&(measured&visible if field=='range' else use)])
                     for field,m in metrics.items()})
        print(tag,key,name,*(round(data[field]['p95'],2) for field in metrics),data['missed'])
        result['regions'][name]=data
    return result


if __name__=='__main__':
    p=Pair(sys.argv[1])
    path=Path(__file__).parent/'transfer'/p.s.name
    path.mkdir(exist_ok=True,parents=True)
    for tag in sys.argv[2:]:
        data=[quality(p,tag,key) for key in ['front','left45']]
        save(path/(p.s.variant+'-'+tag+'-geometry.json'),data)

