"""Calibrate before commitment. A replayable photo budget for Orla.

Keep all three questions separate. How many images enter calibration?
What changes after the first lock? What can be predicted on other images?
"""
import h3_calibrated
import h3_regular
import h3_front_fit
import h3_leg_cameras
import h3_folds
from h3_locks import (HERE,HOME,RUN,ORDERS,base,read,read_build,digest,key,verify,
                      fingerprint as locks_version)
from h3_closure import read_mesh

# A separate lower-leg calibration uses every named camera. When a
# supplementary one is present, the upper body still uses the shorter set.
ROUTES={
    'trio':('trio','Three'),
    'wrap':('wrap','Four · both front angles'),
    'five':('five','Five · left profile'),
    'trioSide':('trio','Four · rear angle'),
    'wrapSide':('wrap','Five · rear angle'),
    'flank6':('five','Six · rear angle for legs'),
}


def contract(name):
    upper,title=ROUTES[name]
    slots=ORDERS[upper].split()
    if name!=upper:
        slots.append('left135')
    return dict(name=name,title=title,upper=upper,slots=slots,body=len(ORDERS[upper].split()))


def options(local):
    return dict(local=local,taper=.022,gradient=dict(length=.012,scale=.022,steps=2,power=2.,bias=.06,
                      direction='surface',slope=.54,fair=.0016,bound=.003))


def version():
    return key([locks_version(),{n:digest(HERE/('h3_'+n+'.py')) for n in
                ('budget','folds','calibrated','regular','front_fit','leg_cameras','foot_fit',
                 'forefoot','optics','ground','patch','face_fit','palm','clearance','motion')}])


def schedule(cfg,book,order,slots):
    return base.build_order(dict(cfg,**{order:slots}),book,order)


def assemble(cfg,book,name):
    spec=contract(name)
    upper=spec['upper']
    n=spec['body']
    slots=spec['slots']
    s=schedule(cfg,book,upper,slots[:n])
    records=h3_regular.build(s)
    token=h3_front_fit.build(records['head'],length=.010,screen=.055)
    records['front']=token
    local=(upper!=name)
    if local:
        s=schedule(cfg,book,name,slots)
        legs=h3_leg_cameras.assemble(s,token,len(slots))
        records.update(shin=legs['shin'],feet=legs['feet'])
        token=legs['feet']
    label=name+' · local' if local else name.capitalize()+' · joint'
    result=h3_calibrated.solve(s,token,len(slots),label,options(local))
    return records,result


def jobs(cfg,book,slots):
    subject=read(HERE/cfg['subject'])
    return base.h3_sequence.run(subject,book['files'],cfg['profile'],order=slots,
                             held=cfg['checks'],dry=True)['order']


def require_images(row,ordered,checks,files):
    if (len(set(ordered+checks))!=len(ordered)+len(checks)
            or [f['job'] for f in row['frames']]!=ordered+checks
            or row['inputs']!={j:files[j]['image.png'] for j in ordered+checks}
            or len(set(row['inputs'].values()))!=len(row['inputs'])):
        raise ValueError('Different photographs or contaminating check in calibrated trial')


def validate(cfg,book,spec,guides,result,*,audit=True):
    ids=jobs(cfg,book,spec['slots'])
    count=spec['body']
    local=count<len(ids)
    seq=result['builds']
    trial=result['trial']
    required={'initial','guarded','hand','head','front'}
    if local:
        required.update(('shin','feet'))
    if (set(guides)!=required or len(seq)!=len(ids) or trial['inputs']!=ids or
            trial['guide']!=guides['feet' if local else 'front'] or trial['recipe']!=options(local)):
        raise ValueError('Inconsistent guide, exposure count or taper')
    for stage,token in guides.items():
        row=read_build(HOME,token)
        read_mesh(HOME,row)
        expected=ids if stage in ('shin','feet') else ids[:count]
        require_images(row,expected,cfg['checks'],book['files'])
        if row['closure']['index']!=len(expected) or [f['job'] for f in row['frames'] if f['used']]!=expected:
            raise ValueError('Changed guide membership')
    prior=None
    for i,token in enumerate(seq):
        row=read_build(HOME,token)
        require_images(row,ids,cfg['checks'],book['files'])
        if (row['settings']['trial']!=trial or row['parent']!=prior or
                row['sequence']['index']!=i+1 or row['sequence']['total']!=len(ids) or
                [f['job'] for f in row['frames'] if f['used']]!=ids[:i+1] or
                result['scores'][i]!=base.score(token)):
            raise ValueError('Changed lock or input membership')
        prior=token
    if audit and verify(seq)!=result['proof']:
        raise ValueError('Changed lock proof')
    return dict(**spec,guides=guides,**result)


def run(cfg,book,name,*,record=None):
    spec=contract(name)
    print(spec['title'],' → '.join(spec['slots']),flush=True)
    if record is None:
        guides,result=assemble(cfg,book,name)
    else:
        guides=record['guides']
        result={k:record[k] for k in ('trial','builds','scores','proof','trace')}
    out=validate(cfg,book,spec,guides,result,audit=record is not None)
    out['folds']=h3_folds.compare({name:out['builds'][-1]})[name]
    print('Checks',out['scores'][-1]['average'],'folds',out['folds'],flush=True)
    return out


def panel(cases,*,check=None):
    """Retain the common windows and error locations independently of the fit."""
    import h3_hold
    import h3_check_regions
    import h3_profile_check
    import h3_foot_checks
    from h3_locks import PREVIOUS,load_study
    study=load_study(read(PREVIOUS)['report'])
    short=read(base.RUN/'short.json')
    names={c['title']:c['builds'][-1] for c in cases.values()}
    if len(names)!=len(cases):
        raise ValueError('Duplicate study label')
    if check is None:
        aliases=h3_hold.compare(names)
    else:
        aliases=check['aliases']
        for label,ident in names.items():
            src=read_build(HOME,ident)
            row=read_build(HOME,aliases[label])
            if (row['trial']!=ident or row['label']!=label or src['glb']!=row['glb']
                    or row['frames']!=h3_hold.common(src)['frames']):
                raise ValueError('Changed comparison')
    return dict(aliases=aliases,regions=h3_check_regions.compare(names),
                profiles=h3_profile_check.compare(short,names,check=check is not None),
                feet=h3_foot_checks.compare(study,names,check=check is not None))


def main():
    import argparse
    import time
    from h3_locks import encode,atomic
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=ROUTES)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--plan',action='store_true')
    mode.add_argument('--check',action='store_true',help='Audit previously saved measurements and exports')
    args=parser.parse_args()
    selected=[args.case] if args.case else list(ROUTES)
    print('Offline · 0 paid calls · 0 retries · $0')
    if args.plan:
        for name in selected:
            spec=contract(name)
            print(name,' → '.join(spec['slots']),f"· first {spec['body']} for body")
        print('The local leg trials use all listed photographs before the first lock.')
        return
    start=time.monotonic()
    cfg=read(base.CONTRACT)
    book=read(base.INDEX)
    base.validate(cfg)
    source=base.sources(cfg,book)
    base.originals(cfg,book,not args.check)
    cases={}
    for name in selected:
        path=RUN/(name+'-joint.json')
        record=read(path) if args.check else None
        result=run(cfg,book,name,record=record)
        if args.check:
            if result!=record:
                raise ValueError('Changed result for '+name)
        else:
            atomic(path,encode(result))
        cases[name]=result
        print(name,key(result),flush=True)
    if not args.case:
        path=RUN/'joint-panel.json'
        previous=read(path) if args.check else None
        if not args.check:
            schedule(cfg,book,'short',ORDERS['short'].split())
            from h3_locks import PREVIOUS,load_study
            try:
                load_study(read(PREVIOUS)['report'])
            except (OSError,ValueError):
                import subprocess
                import sys
                subprocess.run([sys.executable,str(HERE/'h3_feet.py')],check=True)
        other=panel(cases,check=previous)
        result=dict(source=source,solver=version(),results={k:key(v) for k,v in cases.items()},**other)
        if args.check:
            if result!=previous:
                raise ValueError('Study or input has changed')
        else:
            atomic(path,encode(result))
        print('Study',key(result))
    print('Elapsed',round(time.monotonic()-start,1),'s')


if __name__=='__main__':
    main()
