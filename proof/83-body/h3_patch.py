"""Publish and audit a local experiment on a previously closed surface."""
from dataclasses import replace
import numpy as np
from h3_closure import (HOME, HERE, Cache, encode, atomic, read, read_build, read_mesh,
                        Camera, Surface, surface, fit, LIMIT, movement, checks, read_photo)
from h3_verify import closure


def originals(record):
    pins=read(HERE/'h3-turns.json')['files']
    raw=[]
    for f in record['frames']:
        sensor=read_photo(f['job'],pins,record['span'],f['name'],factor=f['shape'][0]//1023)
        v=replace(sensor.view,camera=Camera(**f['camera']))
        if any(f[k]!=value for k,value in v.record().items()):
            raise ValueError("Check original source "+f['name'])
        raw.append(v)
    return raw


def publish(token,tag,label,decision,config,operation):
    """Fingerprint inputs, reload the GLB and score it against untouched fields."""
    record=read_build(HOME,token)
    count=record['closure']['index']
    if (record['settings'].get('paired') or record['source']!='Closed estimate'
            or any(f['used']!=(i<count) for i,f in enumerate(record['frames']))):
        raise ValueError("Require one closed prefix, in order")
    parent=read_build(HOME,record['parent'])
    before=read_mesh(HOME,parent)
    photos=None
    def sensors():
        nonlocal photos
        if photos is None:
            photos=originals(record)
        return photos
    cfg=dict(base=token,tag=tag,settings=config)
    cache=Cache(HOME,False)
    def run(out):
        raw=sensors()
        model,analysis=operation(read_mesh(HOME,record),record)
        support=fit.support(model,raw[:count],LIMIT)
        model=replace(model,prior=np.maximum(model.prior,(support==0).astype('f')))
        path=out/'surface.glb'
        model.export(path,support)
        actual,seen=Surface.reload(path)
        if not all(np.array_equal(a,b) for a,b in (
                (actual.xyz,model.xyz),(actual.faces,model.faces),(support,seen),(actual.prior,model.prior))):
            raise ValueError("Changed GLB")
        evidence=surface.topology(actual.xyz,actual.faces)
        if not evidence['closed'] or evidence['euler']!=record['diagnostic']['audit']['euler']:
            raise ValueError("Surface lost topology")
        return dict(topology=actual.topology(),audit=evidence,changed=movement(before,actual,raw[:count]),
                    unknown=int((seen==0).sum()),supplied=int((actual.prior>0).sum()),analysis=analysis)
    folder,meta=cache.stage('Local '+tag,cfg,run)
    def score(out):
        model,_=Surface.reload(folder/'surface.glb')
        return checks.measure(model,sensors(),LIMIT)
    check,stats=cache.stage('Measure '+tag,dict(solver=folder.name,frames=record['calibration']),score)
    glb=cache.blob(cache.read(folder/'surface.glb'),'glb')
    first=meta['changed'][record['frames'][0]['name']]
    record.update(stage=record['stage']+'-'+tag,label=f"{count:02d} · {label}",
        note=f"Separate extraction. Front lost {first['lost']:,} pixels. Median shared depth change {first['medianMm']:.1f} mm.",
        decision=record['decision']+' '+decision,glb=glb,solver=folder.name,check=check.name,
        diagnostic=meta,settings=dict(record['settings'],**{tag:cfg}),
        stats=dict(topology=meta['topology'],views=stats,unsupported=meta['unknown'],supplied=meta['supplied']))
    ident=cache.blob(encode(record),'json').split('.')[0]
    entry=dict({k:record[k] for k in ('subject','title','task','stage','label','registration','calibration')},key=ident)
    atomic(HOME/'review/catalog'/(ident+'.json'),encode(entry))
    verify=closure(ident,[None]*(count-1)+[record['parent']],None)
    print(ident,verify,flush=True)
    return ident
