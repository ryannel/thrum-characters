"""Locate incompatible silhouette samples before fitting depth or closing a shape."""
import argparse
from pathlib import Path
import numpy as np
from h3_closure import read_build,HOME,read,OUTPUT,Camera,key,atomic,encode
from h3_publish import bank, INDEX
from sculpt.consistency import impossible
from types import SimpleNamespace
from PIL import Image


def cameras(record, n):
    root=HOME/'review'
    frames=record['frames'][:n]
    if len(frames)!=n or any(not f['used'] for f in frames):
        raise ValueError("Check fitted count")
    result=[]
    for f in frames:
        path=root/f['images']['mask']
        if path.name!=f['images']['mask'] or bank.digest(path.read_bytes())!=path.stem:
            raise ValueError("Wrong silhouette")
        with Image.open(path) as im:
            data=np.asarray(im.convert('L'))>0
        if data.shape!=tuple(f['shape']):
            raise ValueError("Wrong outline resolution")
        result.append(SimpleNamespace(name=f['name'],camera=Camera(**f['camera']),foreground=data))
    return result


def compare(series, counts=(6,10), *, tolerance=1., step=.003, subset=None):
    if len(counts)!=2 or not (2<=counts[0]<counts[1]<=len(series['stages'])):
        raise ValueError("Two increasing prefixes required")
    build=series['builds'][series['stages'][-1]['log']['view']]
    record=read_build(HOME,build)
    all_views=cameras(record,counts[-1])
    output=dict(tolerance=tolerance,step=step,span=record['span'],sets={},build=build,
                input=record['registration'],observations={})
    layers={}
    for frame in all_views:
        if subset and frame.name not in subset:
            continue
        name=frame.name
        output['observations'][name]={}
        layers[name]={}
        for n in counts:
            peers=[f for f in all_views[:n] if f is not frame]
            fail=impossible(frame,peers,record['span'],step=step,tolerance=tolerance)
            code='conflict'+str(n)
            output['sets'][code]=[p.name for p in all_views[:n]]
            stats=dict(tested=int(frame.foreground.sum()),rejected=int(fail.sum()),
                       fraction=float(fail.sum()/frame.foreground.sum()),
                       peers=[p.name for p in peers])
            output['observations'][name][code]=stats
            rgb=np.zeros((*fail.shape,3),np.uint8)
            rgb[:]=[14,21,23]
            rgb[frame.foreground]=[154,183,186]
            rgb[fail]=[255,116,55]
            layers[name][code]=rgb
            print(name,code,stats['rejected'],round(100*stats['fraction'],2),flush=True)
    return output,layers


def publish(code,source,summary,layers):
    if not code.startswith('orbit') or not code.isalnum():
        raise ValueError("Choose a safe study name")
    report=bank.read(bank.REVIEW/(source+'.json'))
    cache=bank.Cache(bank.BANK,False)
    refs=read_build(HOME,summary['build'])['frames']
    if set(report['frames'])!=set(layers):
        raise ValueError("Compare the complete set")
    for name,data in layers.items():
        item=report["frames"][name]
        row=next(f for f in refs if f['name']==name)
        if item["job"]!=row['job']:
            raise ValueError("Different capture at "+name)
        for tag,rgb in data.items():
            item['images'][tag]=bank.image(cache,rgb)
            item['placement'][tag]=[0,0,*item['size']]
    report.update(role="h3-"+code,h3Study="Orla · Outline conflicts",conflicts=summary,
                  views=list(layers),finding="Orange marks observed pixels that have no compatible position in the other outlines under these camera estimates. Grey can still contain contradictions. No depth or surface enters the ray test.")
    token=cache.blob(bank.encode(report),"json").split(".")[0]
    with bank.updating(bank.REVIEW/"catalog.json") as catalog:
        catalog["orla"][report["role"]]=dict(title="H3 · Outline conflicts",key=token,views=report["views"],kind="body")
    print(code,token)
    return token


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('--publish')
    cli.add_argument('--source')
    cli.add_argument('--counts',nargs=2,type=int,default=[6,10])
    args=cli.parse_args()
    summary,images=compare(read(args.history),args.counts)
    if args.publish:
        summary['review']=publish(args.publish,args.source,summary,images)
    atomic(OUTPUT/(args.history.stem+'-conflict.json'),encode(summary))
