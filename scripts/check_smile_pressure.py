"""Hide three observed pressure channels and predict them from stretch alone.

Use the exported skin, its original shapes and the unchanged material bake.
This tests material transfer given the motion. It cannot test prediction of
the motion itself, or tell us how an unphotographed person really smiles.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from articulation import normalised,pose_weights
from capture_set import digest
from conform import conform
from exported import parse
from raster import read,raster,interp
from smile_pressure import transfer,TONE
from strain import project_actions,RECT,SIZE,ACTIONS,UPPER,HOLD
from workflow import write


def errors(prediction,updated,reference,mask):
    """Report losses as well as mean change. Include ties explicitly."""
    target=reference[mask].astype('i')
    a=np.abs(target-prediction[mask])
    b=np.abs(target-updated[mask])
    def reading(delta):
        return dict(mae=round(float(delta.mean()),5),p95=float(np.percentile(delta,95)),
                    peak=int(delta.max())) if len(delta) else None
    return dict(samples=len(target),before=reading(a),after=reading(b),
                improved=int(np.sum(b<a)),worse=int(np.sum(b>a)),same=int(np.sum(a==b)))


def masks(uv,t,position):
    # Keep both the entire lower chart and the upper cheek region used to
    # estimate activation. Define them independently of the changed pixels.
    xy=(uv-RECT[:2])*SIZE/RECT[2:]-.5
    i,b,_=raster(np.c_[xy,np.ones(len(xy))],t,SIZE)
    chart=i>=0
    chart[:TONE['height']+18]=False
    x,y,z=interp(position,t,i[chart],b[chart]).T
    selected=np.zeros_like(chart)
    selected[chart]=(abs(x)>20.)&(abs(x)<54.)&(y<-6.)&(y>-40.)&(z>-24.)
    return chart,selected


def audit(name,assets):
    folder=assets/name
    spec=json.loads((folder/'asset.json').read_text())
    if 'compact' in spec['strainAtlas']:
        raise ValueError('This test requires independent observed smile channels')
    for f in ('lod0.glb','strain.png'):
        if digest(folder/f)!=spec['resources'][f]:raise ValueError('Changed '+f)
    fit=conform(name)
    if not set(ACTIONS)<=set(fit.studies):
        raise ValueError('Missing measured smile or stretch in '+name)
    hashes={k:digest(fit.d/fit.studies[k]['source']) for k in ACTIONS}
    source=fit.d/'maps/skin.jpg'
    fit.studies={k:fit.studies[k] for k in ('neutral','compress','blink','stretch')}
    v,t,d,uv=dict(parse(folder/'lod0.glb',('Face',),uv=True))['Face']
    bank=pose_weights()
    oral=spec['oralLight']
    rest=(v-oral['originMeters'])*oral['unit']+normalised(fit,fit.dental_origin)
    poses={key:rest+sum(d[k]*(a*oral['unit']) for k,a in bank[key].items()
                         if a and k in d) for key in ACTIONS}
    original=np.asarray(Image.open(folder/'strain.png'))[:SIZE]
    if original.shape!=(SIZE,SIZE,len(ACTIONS)):raise ValueError('Unknown chart')
    # The upper rows of a full chart contain a different, oblique study.
    # A compact chart leaves it blank. Never copy a hidden target channel.
    old=np.full_like(original,128)
    i=ACTIONS.index('stretch')
    first=TONE['height']+18
    old[first:,:,i]=original[first:,:,i]
    def blank(keys):return np.full((1,1,len(keys)),128,'B')
    projection=project_actions(fit,SimpleNamespace(shapes=d),rest,np.arange(len(rest)),
                               old,blank(HOLD),blank(UPPER),blank(UPPER))
    new=old.copy()
    transfer(fit,uv,t,poses,new,projection,read(source))
    if not np.array_equal(old[:,:,i],new[:,:,i]):raise ValueError('Changed measured stretch')
    chart,query=masks(uv,t,rest)
    results={}
    for k in projection['projected']['smile']:
        i=ACTIONS.index(k)
        a,b,r=(page[:,:,i] for page in (old,new,original))
        changed=a!=b
        changed[:first]=False
        if (changed&~chart).any():raise ValueError('Relief outside chart')
        results[k]=dict(upperCheeks=errors(a,b,r,query),chart=errors(a,b,r,chart),
                        modified=errors(a,b,r,changed))
        print(name,k,results[k],flush=True)
    return dict(observed=hashes,mesh=digest(folder/'lod0.glb'),chart=digest(folder/'strain.png'),
                albedo=digest(source),projection=projection,results=results)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('names',nargs='+')
    cli.add_argument('--assets',type=Path,default=ROOT/'web/public/characters')
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    write(args.out,{n:audit(n,args.assets) for n in args.names})
