"""Fast check of the two smile clips against saved meshes at each export rate.

Use the current driver. Results apply to new playback, not the old keyframes
embedded in the input GLBs. This diagnostic never replaces check_bite.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from inspect_speech import ROOT,PARTS
from capture_set import digest
from exported import parse
from lining_clearance import Clearance,CORRIDOR,welded
from motion import performances
from tongue_path import sweep
from workflow import write


def check(folder,level):
    from check_bite import moving_parts
    model=folder/f'lod{level}.glb'
    info=json.loads((folder/'asset.json').read_text())
    meshes=dict(parse(model,PARTS))
    center=np.array(info['oralLight']['originMeters'])
    scale=info['ipd']*1000./info['pupilSpanMm']
    data={name:((v-center)*1000./scale,t.astype(int),
                {k:d*(1000./scale) for k,d in shapes.items()})
          for name,(v,t,shapes) in meshes.items()}
    data['Mouth']=welded(data['Mouth'])
    vertices=[np.any(d!=0,axis=1) for key,d in data['Mouth'][2].items() if key in CORRIDOR]
    support=np.flatnonzero(np.any(vertices,axis=0)) if vertices else []
    rate=15 if level==2 else 30
    expressive=info['subject'].get('performance')!='quiet'
    clips=performances(expressive,rate)
    out={}
    for name in ('Soft','Smile'):
        weights=clips[name]['channels']
        links=np.column_stack((np.arange(len(weights)-1),np.arange(1,len(weights))))
        if len(links)<2 or not any(frame.get('__closedSmile') for frame in weights):
            raise ValueError(f'No closed smile motion in {name}')
        parts=moving_parts(meshes,center,scale,weights)
        flags={'tongue':sweep(parts,links)(),'faceArch':sweep(parts[1:],links)()}
        if len(support):
            guard=Clearance(data,weights,links,support)
            flags['innerCheek']=guard.test().any(1)
            del guard
        out[name]=dict(intervals=len(links),contacts={k:np.flatnonzero(v).tolist() for k,v in flags.items()})
    return dict(level=level,mesh=digest(model),metadata=digest(folder/'asset.json'),
                rate=rate,expressive=expressive,innerCheekVertices=len(support),clips=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--assets',type=Path,default=ROOT/'web/public/characters')
    p.add_argument('--levels',type=int,nargs='+',choices=(0,1,2),default=[0])
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    reports={}
    failed=False
    for name in args.names:
        reports[name]=[]
        for level in args.levels:
            result=check(args.assets/name,level)
            reports[name].append(result)
            count=sum(len(v) for row in result['clips'].values() for v in row['contacts'].values())
            print(name,level,result['rate'],'fps',count,'contact flags',flush=True)
            failed|=count>0
    write(args.out,dict(clips=reports,playback={k:digest(ROOT/'web'/k) for k in ('poses.js','performance.js')}))
    raise SystemExit(int(failed))
