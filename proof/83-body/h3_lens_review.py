"""Evaluate different foot solutions under exactly the same finite cameras."""
import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
from h3_closure import (read, read_mesh, read_build, HOME, HERE, OUTPUT, key, checks, Cache,
                        atomic, encode, digest, LIMIT, read_photo)
from h3_cameras import View
from h3_sequence import angle
from h3_optics import prepare, registered
from h3_ground import gauge
from h3_hold import common
from h3_check_regions import windows, samples, face_geometry
from depth.section import raster_camera


class Lens(View):
    def render(self,v,t):
        return raster_camera(self.camera,self.camera.project(v),t,*self.z.shape[::-1])


def inspect(series,builds,amount=.75):
    if not np.isfinite(amount) or amount<0 or not builds:
        raise ValueError("Check lens strength and candidate list")
    cache=Cache(HOME,False)
    records={k:read_build(HOME,k) for k in builds}
    first=next(iter(records.values()))
    anchor=read_mesh(HOME,first)
    unused=common(first)['frames']
    if any(row['frames']!=first['frames'] or common(row)!=common(first) for row in records.values()):
        raise ValueError("Cannot compare two different sets of photographs or fits")
    raw,depths=prepare(series)
    files=read(HERE/'h3-turns.json')['files']
    photos=[]
    display=[]
    regions=[]
    offsets=[]
    for f,r in zip(first['frames'],raw,strict=True):
        if f['name']!=r['name'] or r['base'].record()!=f['camera']:
            raise ValueError("Wrong order or calibration")
        photo=read_photo(f['job'],files,first['span'],f['name'],factor=f['shape'][0]//1023)
        if any(f[k]!=value for k,value in replace(photo.view,camera=r['base']).record().items()):
            raise ValueError("Changed original field")
        cam=registered(r,raw[0],depths,amount)
        updated=replace(photo,view=Lens(**dict(vars(photo.view),camera=cam)))
        photos.append(updated)
        display.append(dict(f,camera=cam.record(),angle=angle(cam)))
        if f in unused:
            regions.append((updated,windows(updated)))
            offsets.append(gauge(updated,anchor))
    calibration=key(dict(photos=display,span=first['span'],inputs=first['inputs']))
    summary={}
    for token,row in records.items():
        mesh=read_mesh(HOME,row)
        def run(out):
            normals,_=face_geometry(mesh.xyz,mesh.faces)
            local=[samples(p,window,mesh,normals) for p,window in regions]
            shifted=[samples(replace(p,view=replace(p.view,z=p.view.z+d['offset'])),
                             {'feet':w['feet']},mesh,normals)['feet'][1]
                     for (p,w),d in zip(regions,offsets,strict=True)]
            stats=checks.measure(mesh,[p.view for p in photos],LIMIT)
            return dict(local=local,stats=stats,shifted=shifted)
        check,report=cache.stage('Foot projection',dict(mesh=row['glb'],calibration=calibration,
            anchor=first['glb'],offsets=offsets,
            code=[digest(HERE/name) for name in ('h3_lens_review.py','h3_check_regions.py','h3_ground.py')]),run)
        result={k:v for k,v in row.items() if k not in ('closure','sequence','diagnostic','parent')}
        result.update(subject='orla-lens',title="Orla · Foot cameras",label=row['label'],
            stage='lens-'+token[:16],registration=calibration,calibration=calibration,trial=token,
            frames=display,stats=dict(row['stats'],views=report['stats']),check=check.name,
            source="Camera study",decision="Asterisks mark views unused in fitting. Support comes from the original solve. The lens is estimated from predicted depth and body landmarks.",
            note=f"Matched camera projection · {amount:g} × estimated inverse distance. Check the shins, heels and toes.")
        alias=cache.blob(encode(result),'json').split('.')[0]
        entry=dict({k:result[k] for k in ('subject','title','task','stage','label','registration','calibration')},key=alias)
        atomic(HOME/'review/catalog'/(alias+'.json'),encode(entry))
        score=np.mean([s['feet'] for s in report['local']],axis=0)*100
        summary[token]=dict(alias=alias,feet=score.tolist(),views=report['local'],
                            shifted=report['shifted'],offsets=offsets,anchor=builds[0])
        print(alias,token[:7],'feet',np.round(score,2),'adjusted depth',
              np.round(100*np.mean(report['shifted']),2),flush=True)
    return summary


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('builds',nargs='+')
    cli.add_argument('--amount',type=float,default=.75)
    args=cli.parse_args()
    report=inspect(read(args.history),args.builds,args.amount)
    atomic(OUTPUT/('lens-'+key(report)+'.json'),encode(report))
