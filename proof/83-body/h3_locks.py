"""Reproduce connected, append-only full-body surfaces from the private orbit.

Only the approved photo bank is read. No generation, paid API, pod, or network.
The independent check uses the exported GLBs, not the working scaffold.
"""
import argparse
import json
import time

import h3_check_regions
import h3_growth
import h3_hold
import h3_orbit_replay as base
from h3_closure import (HOME, HERE, Cache, encode, atomic, read, read_build, key, digest)
from h3_lock_audit import verify

RUN=base.RUN/'locks'
PIN=HERE/'orbit-locks.json'
PREVIOUS=HERE/'orbit-feet.json'
# Order key, zero-based indices for optional *pre-lock* calibration, display label.
CASES={
    'three':('trio',[],'Three'),
    'four':('wrap',[],'Four'),
    'five':('five',[],'Five'),
    'seven':('short',[],'Seven'),
    'ten':('alternative',[],'Ten · angles first'),
    'axis':('order',[],'Ten · profiles first'),
    'offset':('five',[1,3,4],'Five · landmarks'),
    'pair':('wrap',[1,2],'Four · landmarks'),
}
ORDERS={
    'trio':'front left45 rear',
    'wrap':'front left45 right45 rear',
    'five':'front left45 rear left right45',
    'short':'front left45 rear left right45 high right',
}


def contract(cfg,name):
    order,indices,title=CASES[name]
    slots=ORDERS[order].split() if order in ORDERS else cfg[order]
    if (len(slots)!=len(set(slots)) or slots[0]!='front' or
            not set(slots)<=set(cfg['order']) or len(indices)!=len(set(indices)) or
            any(i<1 or i>=len(slots) for i in indices)):
        raise ValueError('Invalid observation or calibration order')
    return order,slots,indices,title


def settings(indices):
    spans=[.70,.47,1.1]
    return dict(pitch=.0035,calibrate=indices,
        angle=dict(method='votes',spans=spans,
            fit=dict(radius=.013,bend=.0025,steps=7,along=True,scale=.043),
            gradient=dict(length=.022,fair=.0027,bias=.1,steps=3,power=2.)),
        rear=dict(method='rear',spans=spans,
            fit=dict(radius=.008,taper=.019,bend=.001,strain=.5,parts=7,limit=.095),
            gradient=dict(length=.024,fair=.004,bias=.12,steps=3,power=1.5)))


def solve(cfg,book,name):
    order,slots,indices,title=contract(cfg,name)
    print(title,' '.join(slots),'calibration',indices,flush=True)
    series=base.build_order(dict(cfg,**{order:slots}),book,order)
    cache=Cache(HOME,False)
    recipe=settings(indices)
    views,history=h3_growth.grow(cache,series,recipe)
    builds=h3_growth.present(cache,series,views,history,'lock-'+name,title,recipe)
    return dict(name=name,series=order,slots=slots,calibrate=indices,title=title,
                order=series['order'],builds=builds,stages=[x[0].name for x in history])


def measure(cfg,book,trial):
    name=trial['name']
    order,slots,indices,title=contract(cfg,name)
    cast=read(HERE/cfg['subject'])
    jobs=base.h3_sequence.run(cast,book['files'],cfg['profile'],order=slots,
                             held=cfg['checks'],dry=True)['order']
    builds=trial['builds']
    if (trial!=dict(name=name,series=order,slots=slots,calibrate=indices,title=title,
                   order=jobs,builds=builds,stages=trial['stages']) or
            len(builds)!=len(jobs) or len(trial['stages'])!=len(jobs)):
        raise ValueError('Unexpected trial inputs')
    measures=[]
    for i,token in enumerate(builds):
        row=read_build(HOME,token)
        if (row['settings']['trial']!=dict(recipe=settings(indices),stages=trial['stages']) or
                [f['job'] for f in row['frames']]!=jobs+cfg['checks']):
            raise ValueError('Changed images, order, or recipe')
        stage=row['diagnostic']['stage']
        result=base.score(token)
        result.update(ceiling=stage.get('ceiling'),unsupported=row['stats']['unsupported'])
        if i==0:
            result['shift']=row['diagnostic']['registration']['shift'] if indices else 0.
        measures.append(result)
    proof=verify(builds)
    print(name,proof['rays'],'rays, checks',measures[-1]['average'],flush=True)
    return dict(trial=trial,proof=proof,scores=measures)


def fingerprint():
    names=('landmarks','reveal','lock_audit','bends','check_regions','regions','hold','gradient')
    return key([h3_growth.code(),{n:digest(HERE/('h3_'+n+'.py')) for n in names}])


def compare(cases,study,record=None):
    """Align the controls in a separate viewer bank. Never re-fit these cameras."""
    candidates={c['trial']['title']:c['trial']['builds'][-1] for c in cases.values()}
    candidates['Five · joint']=study['shortlist']['trials']['5']['fits']['head']['build']
    if len(candidates)!=len(cases)+1:
        raise ValueError('Duplicate label')
    if record is not None:
        aliases={c['trial']['title']:record['cases'][k]['alias'] for k,c in cases.items()}
        aliases['Five · joint']=record['joint']['alias']
        for label,token in candidates.items():
            src=read_build(HOME,token)
            alias=read_build(HOME,aliases[label])
            if (alias['trial']!=token or alias['glb']!=src['glb'] or alias['label']!=label
                    or alias['frames']!=h3_hold.common(src)['frames']):
                raise ValueError('Changed comparison cameras')
    else:
        aliases=h3_hold.compare(candidates)
    regions=h3_check_regions.compare(candidates)
    front=base.h3_regions.report(candidates)
    for c in cases.values():
        label=c['trial']['title']
        c.update(alias=aliases[label],regions=regions[label],opening=front[label]['scores'])
    label='Five · joint'
    return dict(alias=aliases[label],regions=regions[label],opening=front[label]['scores'],
                score=base.score(candidates[label]))


def report(parent,study,cfg,book,*,record=None):
    if record is not None and (list(sorted(record['cases']))!=sorted(CASES) or
            record['parent']!=parent or record['solver']!=fingerprint()):
        raise ValueError('The solver, case list or parent is different')
    results={}
    for name in CASES:
        trial=record['cases'][name]['trial'] if record else solve(cfg,book,name)
        results[name]=measure(cfg,book,trial)
    joint=compare(results,study,record)
    return dict(parent=parent,cases=results,joint=joint,solver=fingerprint())


def load_study(parent):
    study=read(base.h3_replay.verify_blob(base.bank.REVIEW,parent+'.json'))
    token=study['shortlist']['trials']['5']['fits']['head']['build']
    base.h3_closure.read_mesh(HOME,read_build(HOME,token))
    return study


def address(parent,token):
    return dict(schema=1,parent=parent,report=token)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    for flag in ('check','candidate','plan'):
        mode.add_argument('--'+flag,action='store_true')
    parser.add_argument('--case',choices=CASES)
    args=parser.parse_args()
    if args.candidate and args.case:
        parser.error('A complete comparison is necessary for a new review address')
    print('Offline · 0 paid calls · 0 retries · $0')
    cfg=read(base.CONTRACT)
    base.validate(cfg)
    if args.plan:
        for name in CASES:
            if args.case and args.case!=name:continue
            _,slots,indices,title=contract(cfg,name)
            print(title,' → '.join(slots),'  pre-lock landmarks',indices)
        print('Four photographs excluded from all fits. Two raster scales per camera.')
        return
    start=time.monotonic()
    book=read(base.INDEX)
    parent=read(PREVIOUS)['report']
    source=base.sources(cfg,book)
    if args.case and not args.check:
        base.originals(cfg,book,True)
        trial=solve(cfg,book,args.case)
        result=measure(cfg,book,trial)
        atomic(RUN/(args.case+'-proof.json'),encode(result))
        print('Reopened',len(trial['builds']),'GLBs')
        return
    try:
        study=load_study(parent)
    except (OSError,ValueError):
        if args.check:raise
        import subprocess
        import sys
        subprocess.run([sys.executable,str(HERE/'h3_feet.py')],check=True)
        study=load_study(parent)
    if source!=study['source']:
        raise ValueError('Reference bank or camera contract changed')
    base.originals(cfg,book,not args.check)
    if args.check:
        token=read(PIN)['report']
        frame=read(base.h3_replay.verify_blob(base.bank.REVIEW,token+'.json'))
        locks=frame.pop('locks')
        if frame!=study or read(PIN)!=address(parent,token):
            raise ValueError('Changed parent or review address')
        if args.case:
            case=locks['cases'][args.case]
            actual=measure(cfg,book,case['trial'])
            if (locks['solver']!=fingerprint() or
                    any(value!=case[k] for k,value in actual.items())):
                raise ValueError('Changed stage')
        elif report(parent,study,cfg,book,record=locks)!=locks:
            raise ValueError('Changed proof')
    else:
        result=report(parent,study,cfg,book)
        cache=base.bank.Cache(base.bank.BANK,False)
        token=cache.blob(encode(dict(study,locks=result)),'json').split('.')[0]
        pin=address(parent,token)
        atomic(base.RUN/PIN.name,(json.dumps(pin,sort_keys=True,indent=2)+'\n').encode())
        if not args.candidate:
            if pin!=read(PIN):
                raise ValueError('Inspect the new candidate before replacing the pin')
            with base.bank.updating(base.bank.REVIEW/'catalog.json') as catalog:
                catalog['orla']['h3-'+base.STUDY]['locks']=token
    print(base.URL+token)
    print('Elapsed',round(time.monotonic()-start,1),'s')


if __name__=='__main__':
    main()
