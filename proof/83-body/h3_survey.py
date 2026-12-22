"""Screen actual head-solver shapes for every front-anchored camera subset.

All trials share the same cameras, including the calibration prefix. Reserve
the four outside images for a later confirmation with fresh calibration.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
from h3_closure import (HOME, HERE, OUTPUT, Surface, read, read_build, encode, atomic, key, digest,
                        observations, on_grid, field, surface, fingerprint)
from depth.rays import face_geometry


@dataclass(frozen=True)
class Probe:
    name: str
    camera: object
    mask: np.ndarray
    valid: np.ndarray
    z: np.ndarray
    normal: np.ndarray

    @classmethod
    def from_view(cls,v):
        # The wide sensor is sampled twice as densely as the other nine.
        stride = round(len(v.z)/340)
        if stride<1:
            raise ValueError("Check screen resolution")
        region = (slice(stride//2,None,stride),)*2
        origin=((.5+stride//2)/stride-.5,)*2
        c = v.camera.resample(1/stride,origin=origin)
        return cls(v.name,c,v.foreground[region],v.valid[region],v.z[region],v.normal[region])

    def measure(self,model,normals):
        h,z=on_grid(self.camera,model,self.z.shape)
        shape=h>=0
        ok=self.valid&shape
        observed=normals[h[ok]]@self.camera.R.T
        match=np.einsum("ij,ij->i",observed,self.normal[ok])>np.cos(np.radians(25))
        return [(shape&self.mask).sum()/(shape|self.mask).sum(),
                np.count_nonzero(np.abs(z[ok]-self.z[ok])<=.02)/self.valid.sum(),
                np.count_nonzero(match)/self.valid.sum()]


def subsets(n):
    if not 3<=n<=10:
        raise ValueError("Use three to ten cameras in a subset survey")
    return [i for i in range(1,1<<n,2) if i.bit_count()>=3]


def shell(exposures,step):
    data,origin=field.field(exposures,step,.38,truncation=.16,slack=.04)
    v,t=surface.exterior(data,origin,step,blur=.86,close=1)
    return Surface(v,t,np.zeros(len(v),'f'))


def screen(mask,exposures,probes,step):
    members=[e for i,e in enumerate(exposures) if (1<<i)&mask]
    model=shell(members,step)
    normals,_=face_geometry(model.xyz,model.faces)
    scores=np.array([p.measure(model,normals) for p in probes])
    if not np.isfinite(scores).all():
        raise ValueError("Invalid probe")
    return dict(count=mask.bit_count(),mask=mask,views=[e.name for e in members],
                euler=surface.topology(model.xyz,model.faces)['euler'],
                scores=np.round(scores,6).tolist(),average=np.round(scores.mean(0),6).tolist())


def ranking(rows):
    out={}
    for n in sorted(set(r['count'] for r in rows)):
        group=[r for r in rows if r['count']==n]
        # Fixed common panel, same number of pixels per sensor. Compare
        # criteria separately. Keep the runner-up to show small margins.
        winners={}
        for i,k in enumerate(['outline','depth','normal']):
            ordered=sorted(group,key=lambda r:(-r['average'][i],r['mask']))
            winners[k]=[r['mask'] for r in ordered[:3]]
        out[str(n)]=winners
    return out


def run(series,step,out,chosen=None):
    if not .006<=step<=.02:
        raise ValueError("Use a coarse screen")
    k=len(series['order'])
    masks=subsets(k)
    if chosen:
        if len(set(chosen))!=len(chosen) or set(chosen)-set(masks):
            raise ValueError("Choose distinct front-anchored sets")
        masks=chosen
    matrix=read_build(HOME,series["builds"][series["stages"][-1]["log"]["view"]])
    if not all(f['used'] for f in matrix['frames'][:k]):
        raise ValueError("Missing selected views")
    tag=key(dict(series=series['builds'],step=step,env=fingerprint(),adapter=digest(Path(__file__))))
    data=read(out) if out.is_file() else dict(schema=1,key=tag,step=step,rows={})
    if data['key']!=tag:
        raise ValueError("Use a new survey file when changing the calibration or the script")
    missing=[i for i in masks if str(i) not in data['rows']]
    if missing:
        start=time.perf_counter()
        raw,exposures=observations(HOME,series,read(HERE/'h3-turns.json')['files'])
        probes=[Probe.from_view(r) for r in raw[:k]]
        data['names']=[v.name for v in probes]
        print('Ready',len(missing),'sets',round(time.perf_counter()-start,1),'s',flush=True)
        for j,mask in enumerate(missing,1):
            data["rows"][str(mask)]=screen(mask,exposures,probes,step)
            if j<5 or j%20==0 or j==len(missing):
                print(j,mask,data["rows"][str(mask)]["average"],round(time.perf_counter()-start,1),'s',flush=True)
                atomic(out,encode(data))
    data['ranking']=ranking(data['rows'].values())
    atomic(out,encode(data))
    for n,r in data['ranking'].items():
        row=data['rows'][str(r['outline'][0])]
        print(n,*row['average'],row['views'],flush=True)
    return data


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('--step',type=float,default=.012)
    cli.add_argument('--masks',type=int,nargs='+')
    cli.add_argument('--out',type=Path,default=OUTPUT/'orbit'/'survey.json')
    args=cli.parse_args()
    run(read(args.history),args.step,args.out,args.masks)
