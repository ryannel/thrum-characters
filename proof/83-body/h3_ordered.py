"""Close an ordered Orla sequence after the hollow stamp. Offline only."""
import argparse
from dataclasses import replace
from pathlib import Path
import time
import numpy as np
from h3_closure import (ROOT, HOME, HERE, OUTPUT, Surface, Cache, encode, atomic, key, read,
                        read_mesh, read_build, digest, fingerprint, observations, fit,
                        LIMIT, close, checks, paired)
from sculpt.sequence import compare, on_grid
import h3_closed_order as back
import h3_transverse as precision
import h3_verify as audit


def signature():
    files=('h3_closure.py','h3_closed_order.py','h3_transverse.py','h3_transverse.cpp',
           'h3_ordered.py','h3_verify.py','h3_optics.py')
    return key(dict(core=fingerprint(),adapter={p:digest(HERE/p) for p in files},
                    projector=digest(ROOT/'pipeline/projector.cpp')))


def witness(mesh,frames):
    return {f['name']+'@'+str(scale):audit.rays(mesh,f,scale)
            for f in frames for scale in (1,2)}


def guard(prior,observed):
    if any(observed.get(name)!=old for name,old in prior.items()):
        raise ValueError('Earlier first hit, depth or empty ray changed')
    if len(observed)!=len(prior)+2:
        raise ValueError('Duplicate camera')


def verify_chart(front,mesh,pixels):
    minimum=back.separated(front,mesh,pixels)
    pairs,marked=precision.detect(mesh.xyz,mesh.faces)
    if pairs or marked.any():
        raise ValueError('Transverse crossings on reload')
    return dict(minimumMm=1000.*minimum,pairs=pairs)


def next_surface(front,prev,views,images,settings,proposal_fn=None):
    mask=views[0].foreground
    camera=views[0].camera
    seed=close(images,settings['pitch'])
    if proposal_fn:
        proposal,source=proposal_fn(seed,images)
    else:
        proposal,source=paired.close(front,camera,mask,seed)
    details=dict(proposal=source)
    if len(images)==2:
        return proposal,details
    history=[(v.name,v.camera,v.z.shape) for v in views[1:-1]]
    model,log=back.reconcile(prev,proposal,camera,mask,history,blend=settings['fade'])
    return model,dict(details,update=log)


def solve(out,front,prev,views,images,frames,settings,prior,proposal_fn):
    model,info=next_surface(front,prev,views,images,settings,proposal_fn)
    support=fit.support(model,views,LIMIT)
    model=replace(model,prior=(support==0).astype('f'))
    path=out/'surface.glb'
    model.export(path,support)
    actual,count=Surface.reload(path)
    if any(not np.array_equal(a,b) for a,b in (
            (actual.xyz,model.xyz),(actual.faces,model.faces),
            (actual.prior,model.prior),(count,support))):
        raise ValueError('GLB changed the surface or the support')
    cert=verify_chart(front,actual,int(views[0].foreground.sum()))
    topology=actual.topology()
    if (topology['components']!=1 or topology['nonmanifoldEdges'] or topology['boundaryEdges']
            or topology['vertices']*2-topology['triangles']!=4):
        raise ValueError('Expected one sealed genus-zero component')
    result=witness(actual,frames)
    guard(prior,result)
    stage=dict(view=views[-1].name,before=compare(views[-1],prev),
               after=compare(views[-1],actual,prev),
               verified={k:dict(changed=0,filled=0) for k in result})
    return dict(stage=stage,chart=cert,proof=result,topology=topology,
                unsupported=int((count==0).sum()),**info)


def score_report(stats,controls):
    m=np.asarray([[row['iou'],row['depth']['within'],row['angle']['within']]
                  for row in (stats[k] for k in controls)])
    return np.round(m.mean(0)*100,2).tolist()


def publish(c,record):
    token=c.blob(encode(record),'json').split('.')[0]
    entry={k:record[k] for k in ('subject','title','task','stage','label','registration','calibration')}
    atomic(c.home/'review/catalog'/(token+'.json'),encode(dict(entry,key=token)))
    return token

def run(series,*,pitch=.006,fade=.018,shape='paired',limit=None,home=HOME):
    if not series.get('held') or (limit is not None and not 1<=limit<=len(series['order'])):
        raise ValueError('Require check photos and a prefix in the current sequence')
    c=Cache(home,False)
    settings=dict(pitch=pitch,fade=fade,shape=shape)
    code=signature()
    raw,images=observations(home,series,read(HERE/'h3-turns.json')['files'])
    source=series['builds'][raw[0].name]
    base=read_build(home,source)
    front=read_mesh(home,base)
    certificate=back.chart(front,raw[0].camera,int(raw[0].foreground.sum()))
    proposal_fn=None
    if shape=='dome':
        import h3_dome as hd
        code=key([code,digest(Path(hd.__file__))])
        first=raw[0]
        _,z=on_grid(first.camera,front,first.z.shape)
        dome=hd.harmonic(first.foreground,z,first.camera.scale)
        def proposal_fn(model,images):
            return hd.propose(front,first.camera,dome,model,images)
    elif shape!='paired':
        raise ValueError('Unknown shape')
    frames=base['frames']
    total=len(images)
    family=key([code,settings,series['builds']])
    parent=None
    profile=shape
    ids=[]
    for i,photo in enumerate(images,1):
        if limit and i>limit:break
        start=time.perf_counter()
        seq=dict(base['sequence'],index=i,profile=profile,family=family)
        name=photo.name
        item=read_build(home,series['builds'][name])
        if (item['calibration']!=base['calibration'] or seq['total']!=total
                or name!=frames[i-1]['name'] or item['sequence']['index']!=i):
            raise ValueError('Mismatched prefix')
        label=f'{i:02} · {name} · {profile.title()}' if i>1 else '01 · Front · Hollow'
        row=dict(item,stage=f'{profile}-{family[:16]}-{i:02}',label=label,parent=parent,sequence=seq,
                 settings=dict(base['settings'],pair=settings),cameraParent=series['builds'][name])
        if i==1:
            prev=front
            prior=witness(front,frames[:1])
            guard({},prior)
            row['diagnostic']=dict(item['diagnostic'],chart=certificate)
        else:
            def build(out):
                return solve(out,front,prev,raw[:i],images[:i],frames[:i],settings,prior,proposal_fn)
            folder,report=c.stage('Close '+name,dict(code=code,settings=settings,prior=parent,
                                                   camera=row['cameraParent']),build)
            current=Surface.reload(folder/'surface.glb')[0]
            checked,stats=c.stage('Score '+name,dict(stage=folder.name,frames=row['calibration']),
                                  lambda out:checks.measure(current,raw,LIMIT))
            glb=c.blob(c.read(folder/'surface.glb'),'glb')
            guard(prior,report['proof'])
            prior=report['proof']
            note=('A single exit per front ray. Earlier hits and empty rays are fixed on both grids. '
                  'The back is inferred where no camera supports it.')
            record=dict(views=stats,topology=report['topology'],unsupported=report['unsupported'],
                        supplied=report['unsupported'])
            diag=dict(report,pose=item['diagnostic']['pose'],pixels={k:v['first'] for k,v in prior.items()})
            row.update(solver=folder.name,check=checked.name,glb=glb,stats=record,
                       note=note,decision=note,diagnostic=diag)
            prev=current
        parent=publish(c,row)
        ids.append(parent)
        print(parent,name,'fit',score_report(row['stats']['views'],[name]),'other',
              score_report(row['stats']['views'],seq['control']),'s',round(time.perf_counter()-start,1),
              'moving',row['diagnostic'].get('update',{}).get('moved','-'),flush=True)
    return dict(schema=1,settings=settings,signature=code,builds=ids,proof=prior)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--series',type=Path,default=OUTPUT/'orbit'/'short.json')
    parser.add_argument('--out',type=Path,default=OUTPUT/'orbit'/'paired.json')
    parser.add_argument('--pitch',type=float,default=.006)
    parser.add_argument('--fade',type=float,default=.018)
    parser.add_argument('--shape',choices=('paired','dome'),default='paired')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    result=run(read(args.series),pitch=args.pitch,fade=args.fade,shape=args.shape,limit=args.limit)
    atomic(args.out,encode(result))
    print('Saved',args.out,'· no AI calls, rentals or retries')


if __name__=='__main__':
    main()
