"""Compare the actual reduced crowns to the same person's detailed teeth.

Project each side of each jaw independently. The opposite row cannot fill a
hole between two premolars. This is a geometric consistency measure, not a
claim that an unobserved surface matches a photograph.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from inspect_speech import ROOT
from articulation import pose_weights
from capture_set import digest
from exported import parse
from lining_clearance import paths
from raster import raster
from workflow import write


def quadrants(p,t,d):
    arcs=csr_matrix((np.ones(t.size),(t.ravel(),np.roll(t,-1,1).ravel())),
                    shape=(len(p),len(p)))
    count,labels=connected_components(arcs,directed=False)
    if count!=28:raise ValueError('Expected 28 independent crowns')
    jaw=np.linalg.norm(d['jawOpen'],axis=1)>1.e-6
    if np.any(jaw[t]!=jaw[t[:,0],None]):
        raise ValueError('Tooth crosses a jaw joint')
    # A translated bite can carry an incisor across the lip origin. Split
    # the ordered crowns in each jaw, never triangles across a fixed x.
    population=np.bincount(labels)
    centre=np.bincount(labels,p[:,0])/population
    lower=np.bincount(labels,jaw)>0
    if lower.sum()!=count//2 or np.any(population<3):
        raise ValueError('Unbalanced or incomplete dental arches')
    group=np.empty(count,int)
    for j in (0,1):
        ids=np.flatnonzero(lower==j)
        order=ids[np.argsort(centre[ids])]
        group[order]=2*j+(np.arange(len(ids))<len(ids)//2)
    group=group[labels[t[:,0]]]
    return [t[group==i] for i in range(4)]


def arc(folder,level,meta):
    model=folder/f'lod{level}.glb'
    if digest(model)!=meta['resources'][model.name]:raise ValueError('Invalid GLB hash')
    v,t,d=dict(parse(model,['Teeth']))['Teeth']
    oral=meta['oralLight']
    p=(v-oral['originMeters'])*oral['unit']
    idx=quadrants(p,t,d)
    def pose(w):
        a=p.copy()
        for k,g in w.items():
            if k in d:a+=d[k]*(g*oral['unit'])
        return a,idx
    return pose,dict(sha256=digest(model),vertices=len(v),triangles=len(t))


def compare(detail,other,yaw,rate):
    if rate<=0 or not np.isfinite([rate,yaw]).all():
        raise ValueError('Need a finite projection and positive sampling rate')
    a=np.radians(yaw)
    c,s=np.cos(a),np.sin(a)
    rotation=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    v,t=detail
    w,f=other
    if len(t)!=4 or len(f)!=4:raise ValueError('Expected both sides of both jaws')
    if not np.isfinite(v).all() or not np.isfinite(w).all():raise ValueError('Invalid projection')
    p=v@rotation
    q=w@rotation
    bounds=np.vstack([p[:,:2],q[:,:2]])*rate
    lo=np.floor(bounds.min(0))-1.
    size=(np.ceil(bounds.max(0))-lo+2).astype(int)
    def project(pos):
        return np.c_[pos[:,:2]*rate-lo,pos[:,2]]
    x,y=project(p),project(q)
    missing=extra=both=0
    worst=delta=0.
    for left,right in zip(t,f):
        if not len(left) or not len(right):raise ValueError('Missing quadrant')
        # Crop the image plane to just the two corresponding quadrants.
        ix=np.vstack([x[np.unique(left),:2],y[np.unique(right),:2]])
        low=np.floor(ix.min(0))-1
        high=np.minimum(size,np.ceil(ix.max(0))+2)
        def depth(a,tri):return raster(a-[*low,0.],tri,*map(int,high-low))[2]
        first=depth(x,left)
        second=depth(y,right)
        seen=first>-9999.
        cut=second>-9999.
        missing+=int((seen&~cut).sum())
        extra+=int((cut&~seen).sum())
        error=abs(first-second)[seen&cut]
        both+=len(error)
        worst=max(worst,float(error.max(initial=0.)))
        delta+=float(error.sum(dtype=float))
    if not both:raise ValueError('No common enamel pixels')
    return dict(missingMm2=round(missing/rate**2,4),extraMm2=round(extra/rate**2,4),
                differenceMm2=round((missing+extra)/rate**2,4),
                depthMaeMm=round(delta/both,5),maxDepthMm=round(worst,5))


def audit(folder,rate,angles):
    meta=json.loads((folder/'asset.json').read_text())
    levels,source=zip(*(arc(folder,i,meta) for i in range(3)))
    pose=pose_weights()
    frames={'rest':{},'full':pose['full'],'transition':paths(25)['full.A'][17],
            'vowel':pose['A'],'jaw':pose['jaw']}
    values={}
    for key,w in frames.items():
        shapes=[m(w) for m in levels]
        values[key]={str(yaw):[compare(shapes[0],q,yaw,rate) for q in shapes[1:]]
                     for yaw in angles}
    print(folder.name,'triangle counts',[x['triangles'] for x in source],
          'rest differences',[row[0]['differenceMm2'] for row in values['rest'].values()],
          flush=True)
    return dict(asset=digest(folder/'asset.json'),levels=source,pxPerMm=rate,weights=frames,
                comparisons=['lod0 to lod1','lod0 to lod2'],poses=values)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('names',nargs='+')
    cli.add_argument('--assets',type=Path,default=ROOT/'web/public/characters')
    cli.add_argument('--rate',type=int,default=10)
    cli.add_argument('--angles',type=int,nargs='+',default=[0,90,35,-53])
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    write(args.out,{n:audit(args.assets/n,args.rate,args.angles) for n in args.names})
