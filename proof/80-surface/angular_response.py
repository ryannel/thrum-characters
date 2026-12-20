"""Locate changes in agreement on the two audited native rasters.

Bin by measured incidence, local variation, position and distance to an
outline. All bins belong to the immutable source. Do not select or align
regions using the candidate. Keep unmatched pixels in the threshold counts.
"""
import csv
from pathlib import Path
import numpy as np
from argparse import ArgumentParser
from ray_changes import measure, name, require


def partition(selection, source, a, b, limit):
    def collect(v):
        return np.bincount(group, weights=v, minlength=n)

    group = selection[source]
    n = group.max() + 1
    x, y = a[source], b[source]
    p = np.isfinite(x)
    q = np.isfinite(y)
    yes = p & q
    first = x <= limit
    last = y <= limit
    return dict(pixels=collect(None), shared=collect(yes), normalLost=collect(first & ~last),
                normalGained=collect(last & ~first), missesBefore=collect(~p), missesAfter=collect(~q),
                sumBefore=collect(np.where(yes, x, 0.)), sumAfter=collect(np.where(yes, y, 0.)),
                sumSqBefore=collect(np.where(yes,x*x,0.)), sumSqAfter=collect(np.where(yes,y*y,0.)))


def bins(direction, normal, width):
    import cv2
    from inspect_pair import CODES
    from depth.inspection import angle
    ref=(direction.astype('f')-127.5)/CODES
    length=np.linalg.norm(ref,axis=-1)
    ref/=np.maximum(length[...,None],.001)
    ref[~normal]=0.
    h,w=normal.shape
    yield 'all', np.zeros((h,w),'i')
    yield 'cosineFifths', np.clip(np.floor(ref[...,2]*5),0,4).astype('i')
    yield 'grid5', (np.arange(h)*5//h)[:,None]*5+np.arange(w)*5//w
    d=cv2.distanceTransform(normal.astype('B'),cv2.DIST_L2,5)
    yield 'edge', np.searchsorted([.01,.04,.16,.32],d/width).astype('i')
    # Deviation from the mean normal over a 1.5 mm scale at a 62.5 mm span.
    smooth=cv2.GaussianBlur(ref,(0,0),.024*width)
    v=angle(ref, smooth/np.maximum(np.linalg.norm(smooth,axis=-1,keepdims=True),.001))
    yield 'localVariation', np.searchsorted([2.,5.,10.,20.],v).astype('i')


def compare(person, seed, first, second):
    from inspect_pair import CODES
    from depth.inspection import angle
    from assessment import CACHE_ROOT, read
    geo = read(CACHE_ROOT/"sheets"/name(person)/f"{seed}-clean"/name(first)/"sculpt"/"geometry.json")
    span = geo.get("after",geo)["span"]
    require(span > 0, "Invalid physical scale")
    samples=[]
    def record(data,card,audit,out,z,direction):
        c,mask,vd,vn,target,codes,base=data
        a=angle(direction,(codes.astype('f')-127.5)/CODES)
        a[~out['hit']]=np.inf
        samples.append((a,codes,vn,audit['rays']['angle10']['tolerance'],c.scale))
    for row in measure(person, seed, first, second, viewer=True, sample=record):
        (a,codes,vn,tolerance,scale),(b,*other)=samples
        samples.clear()
        for label, field in bins(codes,vn,scale*span):
            stats=partition(field,vn,a,b,tolerance)
            for k in ('normalLost','normalGained'):
                require(stats[k].sum()==row[k],"Changed angular support")
            for i,n in enumerate(stats['pixels']):
                if not n:
                    continue
                yield dict(person=person,view=row['view'],before=row['before'],after=row['after'],
                           group=label,bin=i,**{k:int(v[i]) if not k.startswith('sum') else float(v[i]) for k,v in stats.items()})
        print(row['view'],row['normalGained']-row['normalLost'],flush=True)


if __name__=='__main__':
    args=ArgumentParser(description=__doc__)
    args.add_argument('case',type=name)
    args.add_argument('first',type=name)
    args.add_argument('second',type=name)
    args.add_argument('--seed',type=int,default=137)
    args.add_argument('--out',type=Path,required=True)
    opt=args.parse_args()
    rows=list(compare(opt.case,opt.seed,opt.first,opt.second))
    with opt.out.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

