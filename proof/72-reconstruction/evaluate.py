"""Compare read-back meshes in common cameras. No fitted camera is privileged."""
from pathlib import Path
import argparse
import sys
import json
import numpy as np

from prepare import HERE, CACHE, roster, sha
from trial import save
sys.path.insert(0,str(HERE.parent/'70-clay'))
from audit import surface, paired, contour_image
from plates import raw, geometry, save as save_image
from clay import bundle
from clay.observations import all_views, HELD
from clay.fit import initialise, evidence
from clay.project import Camera


def mesh(folder, meta, final):
    report = json.loads((folder/'report.json').read_text())
    path = folder/'clay.glb'
    if report['sha256']!=sha(path) or meta['fit']!=report['fit'] or meta['inputs']!=report['inputs']:
        raise ValueError('Stale fit or model')
    if report.get('additionalFit') != (meta['test'] if final else None):
        raise ValueError('Different evidence partition')
    v,t=surface(path)
    # Remove shoulders before finding the apparent contour or re-estimating
    # placement, including when a camera looks down over the top of the head.
    return v,t[v[t,1].min(1)>-145]


def comparison(name, old, new, final=False):
    dest = HERE/name
    work = CACHE/name
    panels, points, meta = all_views(work/'input')
    bundle.guided_angles(panels)
    body, s, _ = initialise(panels, points, meta['recipe'])
    models = [mesh(work/k,meta,final) for k in (old,new)]
    out = work/new
    data = dict(inputs=meta['inputs'], test=meta['test'], previous=sha(work/old/'clay.glb'),
                latest=sha(out/'clay.glb'), fixed=evidence(panels))
    splits = {'all':panels} if final else {
        'fit':{k:o for k,o in panels.items() if k not in HELD},
        'reserved':{k:o for k,o in panels.items() if k in HELD}}
    for label, obs in splits.items():
        for align in (False,True):
            key=label+('Placed' if align else '')
            r=data[key]=paired(obs,*models,register=align)
            print(name,key,{k:tuple(round(r[m][k],3) for m in ['previous','latest']) for k in r['change']},flush=True)
    # One common image frame for outline overlays, irrespective of placement.
    frames=[contour_image(o,*models) for o in panels.values()]
    save_image(out/'outlines.jpg',np.vstack([np.hstack(frames[:5]),np.hstack(frames[5:])]))
    save(out/'audit.json',data)
    tiles=[]
    for folder in (work/old,out):
        parts=list(geometry(folder/'clay.glb'))
        tiles.append(np.hstack([raw(parts,y,p,400,132,(0,-10,-78)) for y,p in
                                [(0,0),(45,0),(90,0),(-120,0),(0,-26)]]))
    save_image(out/'comparison.jpg',np.vstack(tiles))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--before',default='control')
    parser.add_argument('--after',default='bundle')
    parser.add_argument('--final',action='store_true')
    args=parser.parse_args()
    for subject in roster(args.names):
        comparison(subject,args.before,args.after,args.final)
