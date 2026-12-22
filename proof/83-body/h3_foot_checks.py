"""Score all short sets against one frozen set of four finite check cameras.

Reuse the lens study and its preselected shin datum without fitting anything
to the feet being tested. Keep the parallel scores as a separate control.
"""
from dataclasses import replace
import numpy as np
from h3_closure import (HOME,HERE,read_build,read_mesh,read_photo,read,checks,LIMIT,
                        Cache,encode,atomic,digest,key)
from h3_hold import common
from h3_check_regions import samples,windows,face_geometry
from h3_lens_review import Lens
from h3_optics import Portrait


def controls(study):
    fixed=study['ground']['options']['5']['models']['toes']
    row=read_build(HOME,fixed['alias'])
    anchor=read_build(HOME,fixed['anchor'])
    capture=common(anchor)
    files=read(HERE/'h3-turns.json')['files']
    photos=[]
    display=[]
    for f in capture['frames']:
        lens,=[other for other in row['frames'] if f['job']==other['job']]
        if dict(f,camera=lens['camera'],angle=lens['angle'])!=lens:
            raise ValueError('Different check photograph or membership')
        p=read_photo(f['job'],files,row['span'],f['name'],factor=f['shape'][0]//1023)
        v=Lens(**dict(vars(p.view),camera=Portrait(**lens['camera'])))
        if any(lens[k]!=value for k,value in v.record().items()):
            raise ValueError('Image or field changed')
        photos.append(replace(p,view=v))
        display.append(lens)
    if len(photos)!=4 or len(fixed['offsets'])!=len(photos):
        raise ValueError('Incomplete check cameras')
    return capture,photos,display,fixed


def compare(study,candidates,*,check=False):
    capture,photos,frames,base=controls(study)
    calibration=key(dict(original=capture,lens=frames))
    cache=Cache(HOME,False)
    regions=[{'feet':windows(p)['feet']} for p in photos]
    shifted=[replace(p,view=replace(p.view,z=p.view.z+d['offset']))
             for p,d in zip(photos,base['offsets'],strict=True)]
    results={}
    for label,token in candidates.items():
        row=read_build(HOME,token)
        if common(row)!=capture:
            raise ValueError('Different check cameras')
        mesh=read_mesh(HOME,row)
        def run(out):
            normals,_=face_geometry(mesh.xyz,mesh.faces)
            def score(ps):
                return [samples(p,w,mesh,normals)['feet'] for p,w in zip(ps,regions,strict=True)]
            return dict(local=score(photos),shifted=[s[1] for s in score(shifted)],
                        stats=checks.measure(mesh,[p.view for p in photos],LIMIT))
        scope=dict(mesh=row['glb'],calibration=calibration,anchor=base['anchor'],offsets=base['offsets'],
                   code=[digest(HERE/name) for name in ('h3_foot_checks.py','h3_check_regions.py')])
        if check:
            report=run(None)
        else:
            _,report=cache.stage('Common foot cameras',scope,run)
        copy={k:v for k,v in row.items() if k not in ('closure','sequence','diagnostic','parent')}
        copy.update(subject='orla-lens-checks',title='Orla · Foot checks',label=label,
            stage='foot-check-'+key([token,label])[:16],registration=calibration,
            calibration=calibration,trial=token,frames=frames,stats=dict(row['stats'],views=report['stats']),
            source='Same four unused cameras',decision='These finite cameras were estimated once. Depth depends on each predicted origin.',
            note='Fit order · '+' → '.join(f['name'] for f in row['frames'] if f['used']))
        alias=key(copy)
        entry=dict({k:copy[k] for k in ('subject','title','task','stage','label','registration','calibration')},key=alias)
        path=HOME/'review/catalog'/(alias+'.json')
        if check:
            if read_build(HOME,alias)!=copy or read(path)!=entry:
                raise ValueError('Changed camera comparison')
        else:
            if cache.blob(encode(copy),'json')!=alias+'.json':
                raise ValueError('Unstable comparison key')
            atomic(path,encode(entry))
        results[label]=dict(alias=alias,feet=np.mean(report['local'],axis=0).tolist(),
                       shifted=float(np.mean(report['shifted'])),views=report['local'],
                       perView=report['shifted'],anchor=base['anchor'])
    return results
