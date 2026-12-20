"""Render the planned viewpoints locally. Only the clay-camera trial sends this sheet."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'pipeline'),str(HERE.parent/'70-clay')]
from plates import geometry,raw,save
from banana import sha
from capture_set import roster
from turnaround.rig import VIEWS
from turnaround.diagram import pivot
from turnaround.check import evaluate,detect,circular_error


def section(v,t,n,y=-130):
    """Clip the diagnostic bust to a real plane and cap the cut. Leave the rig intact."""
    inside=v[:,1]>=y
    boundary=t[inside[t].any(1)&~inside[t].all(1)]
    keep=t[inside[t].all(1)]
    if not len(boundary):
        return [('Skin',v,keep,n)]
    vertices=[]
    normals=[]
    faces=[]
    segments=[]
    for tri in boundary:
        polygon=[]
        ends=[]
        for a,b in zip(tri,np.roll(tri,-1)):
            if inside[a]:
                polygon.append(a)
            if inside[a]!=inside[b]:
                frac=(y-v[a,1])/(v[b,1]-v[a,1])
                p=v[a]+frac*(v[b]-v[a])
                ends.append(p)
                polygon.append(len(v)+len(vertices))
                vertices.append(p)
                normals.append(n[a]+frac*(n[b]-n[a]))
        for i in range(1,len(polygon)-1):
            faces.append([polygon[0],polygon[i],polygon[i+1]])
        segments.extend(ends)
    cap=np.vstack([np.mean(segments,axis=0),segments])
    ids=np.arange(1,len(cap)).reshape(-1,2)
    floor=np.c_[np.zeros(len(ids),int),ids]
    return [('Skin',np.vstack([v,vertices]),np.vstack([keep,faces]),np.vstack([n,normals])),
            ('Section',cap,floor,np.tile([0.,-1.,0.],(len(cap),1)))]


def setup(name):
    source=HERE.parent/'70-clay'/name
    path=source/'clay.glb'
    stamp=json.loads((source/'live.json').read_text())
    if stamp['sha']!=sha(path):
        raise ValueError('Viewer version mismatch')
    dest=HERE/name
    dest.mkdir(exist_ok=True,parents=True)
    parts=[]
    for part,v,t,n in geometry(path):
        if part=='Skin':
            parts.extend(section(v,t,n))
        elif part=='Eyes':
            parts.append((part,v,t,n))
    # Eye origin in this GLB. The pivot sits inside the skull at eye height.
    vertices=next(p[1] for p in parts if p[0]=='Skin')
    target=pivot(vertices)
    allpts=np.vstack([v[np.unique(t)] for _,v,t,n in parts])
    span=max(np.max(abs(((allpts-target)@cam.basis.T)[:,:2])) for cam in VIEWS)*1.10
    return dest,stamp,parts,target,span


def render(name,size=480):
    dest,stamp,parts,target,span=setup(name)
    tiles=[]
    for view in VIEWS:
        im=raw(parts,view.azimuth,view.elevation,size,span,center=target)
        tiles.append(im)
    out=np.vstack([np.hstack(tiles[:5]),np.hstack(tiles[5:])])
    save(dest/'target.jpg',out)
    # Face detection here is a stress test of the estimator on known poses.
    # These are featureless clay eyeballs, unlike the colour observations.
    obs=detect(tiles)
    data=dict(input=stamp['sha'],origin=target.tolist(),halfFrameMm=span,
              requested=[view.record() for view in VIEWS])
    if obs[0]:
        recipe=json.loads((ROOT/'sources'/name/'recipe.json').read_text())
        top=np.where(np.any(tiles[0]!=[40,50,54],axis=2))[0].min()
        data['estimates']=evaluate(obs,recipe,top)
        for row in data['estimates']:
            if 'templateRelativeDeg' in row:
                row['templateErrorDeg']=circular_error(row['templateRelativeDeg'],row['targetDeg']).round(2).tolist()
                row['detectorErrorDeg']=circular_error(row['detectorRelativeDeg'],row['targetDeg']).round(2).tolist()
    else:
        data['estimates']=None
    (dest/'reference.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(name,'detectable views',[v.name for o,v in zip(obs,VIEWS) if o])


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('names',nargs='+')
    a=args.parse_args()
    for name in roster(a.names):
        render(name)
