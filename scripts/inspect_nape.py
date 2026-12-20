"""Compare two replays of a short nape on the same head and root bindings.

Counts are local density diagnostics. They do not grade curl shape or style.
An optional probe tracks the original set of guide indices in both runs.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from capture_set import digest
from workflow import write


def load(folder):
    meta=json.loads((folder/'hair.json').read_text())
    guides=folder/'guides.npz'
    if digest(guides)!=meta['files']['guides.npz']:
        raise ValueError('Guides differ from the groom record')
    with np.load(guides) as g:
        return meta,{k:g[k] for k in ('points','observed','triangle','bary')}


def path_offsets(x,y):
    """Distance from each new sample to its own earlier polyline in mm.

    An earlier path may be longer. Only testing corresponding indices
    incorrectly counts a shift in the sampling interval as displacement.
    """
    result=np.empty(y.shape[:2])
    for i,(before,after) in enumerate(zip(x,y)):
        if np.array_equal(before,after):
            result[i]=0.
            continue
        edge=np.diff(before,axis=0)
        delta=after[:,None]-before[None,:-1]
        t=(delta*edge).sum(-1)/np.maximum((edge*edge).sum(-1),1.e-14)
        gap=delta-np.clip(t,0.,1.)[:,:,None]*edge
        result[i]=np.sqrt((gap*gap).sum(-1).min(1))
    return result


def displaced(x,y,ear_top):
    """Measure departures well away from the lower hem, excluding cut ends."""
    distance=path_offsets(x,y)
    def summary(visible):
        used=visible.any(1)
        if not used.any():return
        peak=np.where(visible,distance,0.).max(1)[used]
        return dict(guides=len(peak),movedOverMicron=int(np.sum(peak>.001)),
                    overMm=int(np.sum(peak>1.)),maxMm=float(peak.max()),
                    p95Mm=float(np.percentile(peak,95)))
    return dict(all=summary(np.ones_like(distance,bool)),
                aboveEars=summary(y[:,:,1]>ear_top))


def decode_fibres(folder,record):
    """Audit the stored viewer data. Anchors are exact and checked separately."""
    from hair_strands import decode
    r=record['runtime']
    if json.loads((folder/'manifest.json').read_text())!=r:
        raise ValueError('Different viewer groom')
    pins,traits,tex,_=decode(folder,r)
    m=r['strands']
    if m['points']<3:raise ValueError('Missing fibre shafts')
    xyz=tex[:,1:,:3].astype(float)*m['step']+m['origin']
    xyz=(xyz+np.asarray(record['headMeters'])-record['eyeMeters'])*1000.
    return pins,traits[:,3]>1.5,xyz


def compare_fibres(before,after,nape,spacing):
    """Each point to the earlier shaft, and the tips to the earlier tips.

    Check both directions above the ears, so shortening through a curl
    cannot hide the disappearance of a whole section of hair.
    """
    a,measured,x=before
    b,labels,y=after
    if not np.array_equal(a,b) or not np.array_equal(measured,labels):
        raise ValueError('Different fibre attachments or measurements')
    if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Incompatible fibre samples')
    left=x[:,:,1]>nape['earTopMm']
    right=y[:,:,1]>nape['earTopMm']
    upper=(left|right).any(1)
    ab=path_offsets(x,y)
    ba=path_offsets(y,x)
    peak=np.maximum(np.where(left,ba,0.),np.where(right,ab,0.)).max(1)
    tip=np.linalg.norm(y[:,-1]-x[:,-1],axis=1)
    low=(x[:,-1,1]<nape['rootsMm'])&(x[:,-1,2]<-nape['earMm'])
    def summary(d):
        if not len(d):return
        return dict(count=len(d),overTenthMm=int(np.sum(d>.1)),overMm=int(np.sum(d>1.)),
                    maxMm=float(d.max()),p95Mm=float(np.percentile(d,95)))
    def density(p,r):
        e=p[low,-1]
        if not len(e):return
        n=cKDTree(e).query_ball_point(e,r,return_length=True)
        return dict(median=float(np.median(n)),p95=float(np.percentile(n,95)),peak=int(n.max()))
    return dict(count=len(x),shaftSamples=x.shape[1],aboveEars=summary(peak[upper]),
                measured=summary(np.maximum(ab,ba).max(1)[measured]),
                tips=summary(tip),napeTips=summary(tip[low]),
                densities=[dict(radiusMm=r,before=density(x,r),after=density(y,r))
                           for r in spacing*np.array([.5,1.,1.5])])


def compare(before,after,probe=None,fibres=None):
    a,p=before
    b,q=after
    for k in ('subject','recipe','inputs','profile','eyeMeters','headMeters'):
        if a[k]!=b[k]:raise ValueError('Changed '+k)
    for k in ('triangle','bary','observed'):
        if not np.array_equal(p[k],q[k]):raise ValueError('Changed '+k)
    x,y=p['points'],q['points']
    if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Incompatible guide samples')
    observed=p['observed']!=0
    d=np.linalg.norm(y-x,axis=2)
    nape=a['volume']['nape']
    for k in ('rootsMm','layerMm','earMm','earTopMm','endsMm'):
        if nape[k]!=b['volume']['nape'][k]:raise ValueError('Changed nape reference')
    # Keep membership fixed even when a short cut leaves the low region.
    # Both planes belong to the unchanged groom frame.
    low=(x[:,-1,1]<nape['rootsMm'])&(x[:,-1,2]<-nape['earMm'])
    spacing=float(np.median(cKDTree(x[:,0]).query(x[:,0],k=2)[0][:,-1]))
    def density(ids,radius):
        if not np.any(ids) or radius<=0.:raise ValueError('Empty or invalid sample')
        def count(paths):
            e=paths[ids,-1]
            counts=cKDTree(e).query_ball_point(e,radius,return_length=True)
            return dict(median=float(np.median(counts)),p95=float(np.percentile(counts,95)),
                        peak=int(counts.max()))
        return dict(radiusMm=radius,guides=int(ids.sum()),before=count(x),after=count(y))
    result=dict(subject=a['subject'],guides=[v['files']['guides.npz'] for v in (a,b)],
                roots=len(x),observed=int(observed.sum()),maxRootDeltaMm=float(d[:,0].max()),
                maxObservedDeltaMm=float(d[observed].max()) if observed.any() else None,
                movedOverMicron=int(np.sum(d.max(1)>.001)),rootSpacingMm=spacing,
                densities=[density(low,spacing*f) for f in (.5,1.,1.5)],
                departure=displaced(x,y,nape['earTopMm']),
                spacing=b['volume']['nape'].get('spacing'))
    if probe is not None:
        point=np.asarray(probe[:3])
        radius=probe[3]
        ids=np.linalg.norm(x[:,-1]-point,axis=1)<=radius
        result['probe']=dict(pointMm=point.tolist(),**density(ids,radius))
    if fibres:
        result['fibres']=compare_fibres(decode_fibres(fibres[0],a),decode_fibres(fibres[1],b),nape,spacing)
        result['fibres']['streams']=[r['runtime']['strands']['sha256'] for r in (a,b)]
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('before',type=Path)
    cli.add_argument('after',type=Path)
    cli.add_argument('--fibres',type=Path,nargs=2,metavar=('OLD_PUBLIC_HAIR','NEW_PUBLIC_HAIR'))
    cli.add_argument('--probe',nargs=4,type=float,metavar=('X','Y','Z','RADIUS'))
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    result=compare(load(args.before),load(args.after),args.probe,args.fibres)
    write(args.out,result)
    print(result)
