"""Pair material readings on the same exposed tooth surfaces.

This isolates appearance. Use check_oral_material.py on each set of
matched photographs. Never silently replace a lost patch by a different
set of pixels. Give each sampled region one vote, including a small cusp.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def errors(record):
    ref,web=record['ref'],record['web']
    d=np.subtract(ref['rgb'],web['rgb'])
    y=np.subtract(ref['luma'],web['luma'])
    if d.shape!=(3,) or y.shape!=(4,) or not np.isfinite(np.r_[d,y]).all():
        raise ValueError('Invalid colour reading')
    return dict(rgb=float(abs(d).mean()),redMinusBlue=float(abs(d[0]-d[2])),
                brightness=float(abs(y[1])),contrast=float(abs(y[2]-y[0])))


def reading(data):
    for subject,studies in sorted(data.items()):
        for pose,sites in sorted(studies.items()):
            for name,record in sorted(sites.items()):
                if name.split('.')[0] not in ('maxilla','mandible') or 'ref' not in record:continue
                if 'web' not in record:raise ValueError(f'No paired surface for {subject} {pose} {name}')
                yield (subject,pose,name),record


def aggregate(rows):
    if not rows:return dict(regions=0)
    def mean(k):
        return {key:round(float(np.mean([r[k][key] for r in rows])),4) for key in rows[0][k]}
    return dict(regions=len(rows),before=mean('before'),after=mean('after'),
                worse={key:sum(r['after'][key]>r['before'][key]+1.e-7 for r in rows)
                       for key in rows[0]['before']})


def compare(first,last):
    a,b=dict(reading(first)),dict(reading(last))
    if not a or set(a)!=set(b):
        raise ValueError('Different or empty sets of visible patches '+str(sorted(set(a)^set(b))))
    rows=[]
    for site,record in a.items():
        name,pose,region=site
        if {k:v for k,v in record.items() if k!='web'}!={k:v for k,v in b[site].items() if k!='web'}:
            raise ValueError('Changed tooth coverage or reference '+str(site))
        rows.append(dict(subject=name,pose=pose,region=region,samples=record['samples'],
                         before=errors(record),after=errors(b[site])))
    result={}
    for jaw in ('maxilla','mandible'):
        selected=[r for r in rows if r['region'].startswith(jaw+'.')]
        rear=[r for r in selected if r['region'].endswith('.rear')]
        front=[r for r in selected if not r['region'].endswith('.rear')]
        result[jaw]=dict(centralThroughSide=aggregate(front),rear=aggregate(rear),
            subjects={n:aggregate([r for r in front if r['subject']==n]) for n in sorted(first)},
            zones={p:aggregate([r for r in selected if r['region'].endswith('.'+p)])
                   for p in ('center','lateral','side','rear')})
    return dict(method='Equal weight per common visible patch. Mean absolute differences in 8-bit sRGB. '
                       'Brightness is median luminance. Contrast uses the 90th minus 10th percentile.',
                summary=result,patches=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before',type=Path)
    parser.add_argument('after',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    raw=[p.read_bytes() for p in (opt.before,opt.after)]
    data=compare(*(json.loads(record) for record in raw))
    data['inputs']=[hashlib.sha256(record).hexdigest() for record in raw]
    opt.out.parent.mkdir(exist_ok=True,parents=True)
    opt.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for jaw,result in data['summary'].items():
        for key in ('centralThroughSide','rear'):
            print(jaw,key,result[key])


if __name__=='__main__':main()
