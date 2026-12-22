"""Count every camera subset against a single closed reference surface."""
import argparse
from pathlib import Path
import numpy as np
from h3_closure import read_mesh, read_build
from h3_sequence import HOME, OUTPUT, read, encode, atomic
from h3_sources import geometry, candidate, TEN
from h3_publish import bank


def pack(values):
    if not 1<=len(values)<=10:
        raise ValueError("This review packs up to ten cameras")
    bits=np.zeros(len(values[0]),np.uint16)
    for i,mask in enumerate(values):
        bits |= np.asarray(mask,dtype='uint16')<<i
    return bits


def raster(hit,clean,blue):
    """Two low bytes for the mask and one for the global pigment veto."""
    out=np.zeros((*hit.shape,3),np.uint8)
    use=hit>=0
    data=clean[hit[use]]
    out[use]=np.stack((data&255,data>>8,1+blue[hit[use]].astype('uint8')),axis=-1)
    return out


def count(bits, weights, size):
    """Area with >=1 and >=2 independent input files, excluding zero-weight regions."""
    if len(bits)!=len(weights) or np.any(weights<0) or not np.isfinite(weights).all():
        raise ValueError("Invalid area weights")
    masks=np.arange(1<<size,dtype=np.uint16)
    hist=np.bincount(bits,weights,minlength=len(masks))
    if len(hist)!=len(masks):
        raise ValueError("Out-of-range camera mask")
    used=np.flatnonzero(hist)
    shared=masks[:,None]&used[None,:]
    repeat=shared&(shared-1)
    return np.array([(shared!=0)@hist[used],(repeat!=0)@hist[used]]).T


def enumerate_sets(groups, area, clean, blocked, seen, stable, n):
    if any(v.shape!=area.shape for v in [clean,blocked,seen,stable]) or not np.isclose(area.sum(),1):
        raise ValueError("Use one weight per facet")
    scores={}
    for k,region in groups.items():
        w=area*region
        if w.sum()<=0:
            raise ValueError("Missing surface region "+k)
        w=w/w.sum()
        clear=count(clean,w*~blocked,n)
        visibility=count(seen,w,n)
        conflict=count(clean,w*blocked,n)
        robust=count(stable,w*~blocked,n)
        scores[k]=np.round(np.column_stack((visibility,clear,conflict[:,0],robust[:,0])),6)
    return scores


def frontier(names, scores):
    """Report a separate winner for visibility, repeatability and colour at each price."""
    if names[0]!="Front":
        raise ValueError("First view must always be included")
    out={}
    for cost in range(1,len(names)+1):
        subset=[k for k in range(1,1<<len(names),2) if k.bit_count()==cost]
        row={}
        for label,metric in [('visible',0),('overlap',1),('colour',2),('repeat',3),('stable',5)]:
            k=max(subset,key=lambda i:(scores[i,metric],scores[i,3],scores[i,2],-i))
            row[label]=dict(mask=k,views=[v for j,v in enumerate(names) if k&(1<<j)],scores=scores[k].tolist())
        out[str(cost)]=row
    return out


def inspect(series,build,*,margin=.01,paint=False):
    record=read_build(HOME,build)
    if not record.get('closure') or not record['diagnostic']['audit']['closed']:
        raise ValueError("Visibility requires one closed reference")
    mesh=read_mesh(HOME,record)
    centres,normal,area=geometry(mesh)
    frames=record['frames'][:len(series['order'])]
    names=[f['name'] for f in frames]
    if set(names)!=set(TEN) or len(frames)!=10 or [f["job"] for f in frames]!=series['order']:
        raise ValueError("Compare the same ten images")
    flags,clean,seen,safe=[],[],[],[]
    images={}
    for f,stage in zip(frames,series["stages"],strict=True):
        if f['camera']!=stage['camera'] or stage['log']['view']!=f['name']:
            raise ValueError("Changed registered view")
        a=candidate(f,mesh,centres,normal,HOME/"review")
        initial=stage["meta"].get('initial',f["camera"])
        b=(a if initial==f['camera'] else
           candidate(dict(f,camera=initial),mesh,centres,normal,HOME/"review"))
        flags.append(a['ink']|b['ink'])
        seen.append(a['seen'])
        clean.append(a['clean']&(a['margin']>margin))
        safe.append(clean[-1]&b['clean']&(b['margin']>margin))
        if paint:
            images[f['name']]=a['hit']
    masks,visible,stable=[pack(v) for v in (clean,seen,safe)]
    ink=np.logical_or.reduce(flags)
    span=record["span"]
    height=.5-centres[:,1]/span
    regions={'Body':np.ones_like(ink),'Head':height<.15,
             'Hands':(np.abs(centres[:,0])>.204*span)&(height>.463)&(height<.64),'Feet':height>.917}
    scores=enumerate_sets(regions,area,masks,ink,visible,stable,len(names))
    best=frontier(names,scores['Body'])
    count=record['closure']['index']
    summary=dict(build=build,count=count,names=names,margin=margin,blocked=round(float(area[ink].sum()),6),
                 columns=['visible','overlap','clear','repeat','conflict','stable'],
                 area={k:v.tolist() for k,v in scores.items()},best=best)
    if paint:
        cache=bank.Cache(bank.BANK,False)
        images={k:bank.image(cache,raster(v,masks,ink)) for k,v in images.items()}
    return summary,images


def publish(key,source,series,summary,images):
    ref=read_build(HOME,summary['build'])
    report=bank.read(bank.REVIEW/(source+'.json'))
    cache=bank.Cache(bank.BANK,False)
    if not key.isalnum() or not key.startswith('orbit') or not images:
        raise ValueError("Name an orbit study")
    for f in ref['frames'][:10]:
        item=report["frames"][f["name"]]
        if f["job"]!=item["job"]:
            raise ValueError("Incompatible reference display")
        item["images"]["eligible"]=images[f["name"]]
        item["placement"]["eligible"]=[0,0,*item["size"]]
    report.update(role="h3-"+key,h3Study="Orla · Camera subsets",selection=summary,
                  views=summary['names'],finding="The mesh and all camera calibrations stay fixed. Toggle sources to test colour and visibility. This is an upper bound on usable skin.")
    token=cache.blob(bank.encode(report),"json").split(".")[0]
    with bank.updating(bank.REVIEW/"catalog.json") as catalog:
        catalog["orla"][report["role"]]=dict(title="H3 · Camera subsets",key=token,views=report["views"],kind="body")
    print(key,token)
    return token


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("history",type=Path)
    cli.add_argument("build")
    cli.add_argument("--publish",metavar="NAME")
    cli.add_argument("--source",help="Pinned native turn record")
    cli.add_argument("--margin",type=float,default=.01)
    args=cli.parse_args()
    series=read(args.history)
    data,images=inspect(series,args.build,paint=bool(args.publish),margin=args.margin)
    path=OUTPUT/(args.history.stem+"-choice-"+args.build[:10]+".json")
    atomic(path,encode(data))
    if args.publish:
        publish(args.publish,args.source,series,data,images)
    print(path)
    for n,result in data['best'].items():
        print(n,result['colour']['mask'],*[round(result[k]['scores'][i]*100,2)
            for k,i in (('visible',0),('overlap',1),('colour',2),('repeat',3),('stable',5))])
