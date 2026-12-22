"""Close the same photographic prefix after estimating motion of the limbs.

Keep the accepted view sequence immutable. Exact camera and reference keys
allow comparison against unaltered working fields in the shared viewer.
"""
import argparse
from pathlib import Path
from h3_closure import (HOME, HERE, OUTPUT, Cache, encode, atomic, read, read_build,
                        read_mesh, observations, one, digest, fingerprint)
from h3_motion import OPTIONS, adjusted, joints, measure_limb
from h3_verify import closure


def register(cache,ident,variant,description,options,meta,limbs,home=HOME):
    row=read_build(cache.home,ident)
    if row['settings'].get("paired") or not row['diagnostic']['audit']['closed']:
        raise ValueError("This is an unlocked exterior comparison")
    source=cache.home/'review'/row['glb']
    dest=Cache(home,False)
    if source.name!=row['glb'] or dest.blob(source.read_bytes(),'glb')!=row['glb']:
        raise ValueError("Different GLB")
    row['stage']+='-'+variant
    row['label']=f"{row['closure']['index']:02d} · {description}"
    row['decision']+=' '+description+'. Motion is an estimate. Scores and support use the original fields.'
    row['settings']['motion']=options
    row['diagnostic']['motion']=meta
    row['diagnostic']['forearms']=limbs
    out=dest.blob(encode(row),'json').split('.')[0]
    entry=dict({k:row[k] for k in ('subject','title','task','stage','label','registration','calibration')},key=out)
    atomic(home/'review/catalog'/(out+'.json'),encode(entry))
    return out


def fit(series,n,label,detail=True):
    if not 3<=n<=len(series['order']) or label not in OPTIONS or not OPTIONS[label]:
        raise ValueError("Choose a registered prefix and an adjustment")
    files=read(HERE/'h3-turns.json')['files']
    raw,working=observations(HOME,series,files)
    world,radius,targets=joints(series,working[:n],files)
    options=OPTIONS[label]
    views,meta=adjusted(working[:n],world,radius,targets,options)
    order=[series['builds'][item['log']['view']] for item in series['stages']]
    cfg=read(HERE/'orla-study.json')['local' if detail else 'coarse']
    environment=fingerprint()
    environment.update(adjustment=options,adapter={name:digest(HERE/(name+'.py')) for name in (
        'h3_motion','h3_closure','h3_wrist','h3_refine','h3_distal','h3_localfit')})
    # Stage into a private work cache. Publish only the correctly labelled variant.
    cache=Cache(OUTPUT/'adjusted',False)
    accepted=read_build(HOME,order[n-1])
    parent=HOME/'review'/accepted['glb']
    if parent.name!=accepted['glb'] or cache.blob(parent.read_bytes(),'glb')!=parent.name:
        raise ValueError("Restore the accepted parent")
    trial=one(cache,series,accepted,raw,views,n,cfg,environment)
    candidate=read_build(cache.home,trial['build'])
    model=read_mesh(cache.home,candidate)
    report=measure_limb(model,raw[0],world,radius)
    description={'range':'Arm range','move':'Arm position','both':'Arm range and position',
                 'gentle':'Arm range and position ½','limbs':'Arm and leg motion',
                 'elbows':'Forearm range','nudge':'Forearm position and range'}[label]
    if not detail:
        description+=' · coarse'
    token=register(cache,trial['build'],label,description,options,meta,report)
    verification=closure(token,order,None)
    print(token,verification,flush=True)
    return dict(build=token,arms=report,topology=verification)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('--count',type=int,required=True)
    cli.add_argument('--use',choices=list(OPTIONS)[1:],default='range')
    cli.add_argument('--coarse',action='store_true')
    args=cli.parse_args()
    output=fit(read(args.history),args.count,args.use,not args.coarse)
    suffix='-coarse' if args.coarse else ''
    name=f"{args.history.stem}-fit-{args.use}-{args.count}{suffix}.json"
    atomic(OUTPUT/name,encode(output))
