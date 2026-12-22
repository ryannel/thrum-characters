"""Replay the comparison of four, five, six and ten body cameras offline.

The original ten-camera study is a separate, immutable parent. The shorter
order comes from an outline screen over every front-anchored combination
with at least three observations. Only the finalists see the check photos
during scoring. No check photo enters a fit.
"""
import argparse
import json
import time
import numpy as np
import h3_orbit_replay as base
import h3_check_regions
import h3_clearance
import h3_face_fit
import h3_intersections
import h3_localfit
import h3_palm
import h3_survey
from h3_closure import read_mesh, read_build
from h3_orbit_replay import (HERE, HOME, RUN, PIN, INDEX, CONTRACT, URL, STUDY,
                             atomic, encode, read, key, bank, ids, score,
                             h3_hold, h3_regions, h3_replay, h3_verify)

RESULT=HERE/'orbit-shortlist.json'
COUNTS=(4,5,6,10)


def detail(series,token,n):
    if read_build(HOME,token)['closure']['index']!=n:
        raise ValueError("Wrong number of cameras")
    control=h3_clearance.build(series,token)
    hand=h3_palm.build(control,protect='surface')
    head=h3_face_fit.build(hand,fair=4)
    out=dict(standard=token,guarded=control,hand=hand,head=head)
    if n==5:
        out['smooth']=h3_palm.build(control,protect='surface',mode='front')
        out['free']=h3_palm.build(control,protect='none')
    return out


def shorter(order,screen):
    """The 3-view winner plus the camera added by each outline winner."""
    if len(order)!=10 or len(set(order))!=10 or order[0]!='front':
        raise ValueError("Check original cameras")
    picks=[]
    prior=0
    for i in range(3,8):
        mask=screen[str(i)]['outline'][0]
        if mask.bit_count()!=i or mask&prior!=prior or not mask&1 or mask>=1<<len(order):
            raise ValueError("Reassess non-nested winners before selecting an order")
        extra=[k for j,k in enumerate(order) if (mask^prior)&(1<<j)]
        if i==3:
            if set(extra)!={'front','left45','rear'}:
                raise ValueError("Changed three-camera result")
            extra=['front','left45','rear']
        picks+=extra
        prior=mask
    return picks


def survey_record(series):
    data=h3_survey.run(series,.012,RUN/'survey.json')
    masks=h3_survey.subsets(10)
    if sorted(map(int,data['rows']))!=masks:
        raise ValueError("Incomplete front-anchored survey")
    for mask in masks:
        r=data['rows'][str(mask)]
        if (r['mask']!=mask or r['count']!=mask.bit_count() or
                r['views']!=[name for j,name in enumerate(data['names']) if mask&(1<<j)] or
                np.shape(r['scores'])!=(10,3) or
                not np.allclose(np.mean(r['scores'],axis=0),r['average'],rtol=0,atol=1.1e-6)):
            raise ValueError("Invalid subset scores")
    return dict(count=len(masks),step=data['step'],digest=key(data),rank=data['ranking'],
                results=[[mask,r['euler'],*r['average']] for mask in masks for r in [data['rows'][str(mask)]]])


def guard(token,expected):
    """Independently verify the exported front after the reverse hand fit."""
    a,b=(read_build(HOME,t) for t in (token,expected))
    if a['frames']!=b['frames'] or a['settings']['handsFit']['base']!=expected:
        raise ValueError("The rear hand correction needs the identical closed parent")
    p,q=(read_mesh(HOME,row) for row in (a,b))
    out=[]
    for scale in (1,2):
        frame=a['frames'][0]
        observed=h3_verify.rays(p,frame,scale)
        if observed!=h3_verify.rays(q,frame,scale):
            raise ValueError("Rear hand fitting moved an existing front ray")
        out.append(key(observed))
    return out


def checks(records):
    """Rebuild the evidence using saved GLBs, unaltered fields and check cameras."""
    selected=records['5']
    compare={n:r['head'] for n,r in records.items()}
    for name in ('guarded','smooth','hand','free'):
        compare[name]=selected[name]
    return dict(held=h3_check_regions.compare(compare),regions=h3_regions.report(compare))


def capture_report(rows):
    out={}
    for n,r in rows.items():
        scores={name:score(k) for name,k in r.items()}
        if any(s['euler']!=2 or s['components']!=1 for s in scores.values()):
            raise ValueError("Inspect topology before comparing methods")
        health={k:h3_intersections.inspect(r[k]) for k in ('standard','head')}
        if health['head']['pairs']:
            raise ValueError("Crossings remain in "+n)
        row=read_build(HOME,r['hand'])
        transfer=row['diagnostic']['analysis']
        out[n]=dict(fits=scores,health=health,transfer=transfer,front=guard(r['hand'],r['guarded']))
    return out


def compare_trials(rows):
    return h3_hold.compare({n+' views · Guarded':trial['head'] for n,trial in rows.items()})


def assemble(parent,cfg,book):
    order=read(RUN/'order.json')
    if ids(order)!=[q['build'] for q in parent['order']['locked']]:
        raise ValueError("Restore the original camera study")
    survey=survey_record(order)
    path=shorter(cfg['order'],survey['rank'])
    short=base.build_order(dict(cfg,short=path),book,'short')
    coarse=base.close(short,cfg['coarse'],list(range(3,8)),'short-closed')
    detailed=base.close(short,cfg['local'],[4,5],'short-detail')
    study=dict(locked=[score(i) for i in ids(short)],closed={str(i):score(v) for i,v in coarse.items()},
               detail={str(i):score(v) for i,v in detailed.items()})
    study['verified']=base.verify_surface(study)
    records={}
    for n in COUNTS:
        series=short if n<6 else order
        token=h3_localfit.fit(series,n,'elbows')['build']
        records[str(n)]=detail(series,token,n)
        atomic(RUN/f'fits{n}.json',encode(records[str(n)]))
    results=capture_report(records)
    return dict(parent=read(PIN)['report'],survey=survey,short=study,path=path,
                focus=5,trials=results,aliases=compare_trials(records),**checks(records))


def verify(data,parent,cfg):
    if data['parent']!=read(PIN)['report'] or data['focus']!=5:
        raise ValueError("Check shortlist parent and selection")
    path=shorter(cfg['order'],data['survey']['rank'])
    results=data['survey']['results']
    if (path!=data['path'] or len(results)!=502 or data['survey']['count']!=len(results)
            or [item[0] for item in results]!=h3_survey.subsets(10)):
        raise ValueError("Incomplete subset survey")
    ranking=h3_survey.ranking([dict(mask=m,count=m.bit_count(),average=r) for m,e,*r in results])
    if ranking!=data['survey']['rank']:
        raise ValueError("Wrong screen ranking")
    short=data['short']
    if (base.verify_surface(short)!=short['verified']
            or any(score(r['build'])!=r for r in short['locked']+
                   list(short['detail'].values())+list(short['closed'].values()))):
        raise ValueError("Changed shorter order")
    expected=[cfg['order'].index(k) for k in path]
    if [v['view'] for v in short['locked']]!=[parent['cameras'][j]['name'] for j in expected]:
        raise ValueError("Wrong shorter sequence")
    rows={}
    for n in COUNTS:
        trial=data['trials'][str(n)]
        slots=short if n<6 else parent['order']
        parents=[item['build'] for item in slots['locked']]
        tokens={k:v['build'] for k,v in trial['fits'].items()}
        for name,token in tokens.items():
            h3_verify.closure(token,parents,None)
            if read_build(HOME,token)['closure']['index']!=n:
                raise ValueError("Unexpected prefix")
        alias=read_build(HOME,data['aliases'][str(n)+' views · Guarded'])
        fit=read_build(HOME,tokens['head'])
        if (alias['trial']!=tokens['head'] or alias['glb']!=fit['glb'] or
                alias['frames']!=h3_hold.common(fit)['frames']):
            raise ValueError("Different fit in shared check cameras")
        rows[str(n)]=tokens
    if data['trials']!=capture_report(rows):
        raise ValueError("Changed clearance, surface or score")
    if any(v!=data[k] for k,v in checks(rows).items()):
        raise ValueError("Changed regional score")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true',help="Reload and audit the pinned report and surfaces")
    mode.add_argument('--candidate',action='store_true',help="Leave a proposed report under the private cache")
    mode.add_argument('--plan',action='store_true',help="List the offline work")
    args=cli.parse_args()
    stamp=time.perf_counter()
    print("Orla · offline, no network, no AI calls, downloads, retries or rentals",flush=True)
    if args.plan:
        print("Verify the existing study or restore it offline. Compare every 3+ subset with a front.")
        print("Refit a shorter order. Check four, five, six and ten against the same four unused pictures.")
        print("Audit crossings, first hits, hand and face controls and regional agreement.")
        return
    cfg,book=read(CONTRACT),read(INDEX)
    signature=base.sources(cfg,book)
    pin=read(PIN)
    if signature!=pin['source']:
        raise ValueError("Raw files or original contract changed")
    try:
        if not args.check and not (RUN/'order.json').exists():
            raise ValueError("Need camera order")
        parent=read(h3_replay.verify_blob(bank.REVIEW,pin['report']+'.json'))
        base.check_run(parent,cfg,signature)
    except (OSError,ValueError):
        if args.check:
            raise
        parent=base.assemble(cfg,book,signature,base.originals(cfg,book,True))
        if bank.Cache(bank.BANK,False).blob(encode(parent),'json')!=pin['report']+'.json':
            raise ValueError("Restore the original orbit first")
    if args.check:
        result=read(RESULT)
        token=result['report']
        frame=read(h3_replay.verify_blob(bank.REVIEW,token+'.json'))
        data=frame.pop('shortlist')
        if frame!=parent or result!=dict(schema=1,report=token,parent=pin['report']):
            raise ValueError("Changed parent or shortlist address")
        verify(data,parent,cfg)
        if read(bank.REVIEW/'catalog.json')['orla']['h3-'+STUDY].get('results')!=token:
            raise ValueError("Restore the gallery by running the offline replay")
    else:
        data=assemble(parent,cfg,book)
        result=dict(parent,shortlist=data)
        token=bank.Cache(bank.BANK,False).blob(encode(result),'json').split('.')[0]
        proposed=dict(schema=1,report=token,parent=pin['report'])
        atomic(RUN/RESULT.name,(json.dumps(proposed,indent=2,sort_keys=True)+'\n').encode())
        if not args.candidate:
            if read(RESULT)!=proposed:
                raise ValueError("Unrecognised result. Inspect the proposal before publishing.")
            with bank.updating(bank.REVIEW/'catalog.json') as catalog:
                catalog['orla']['h3-'+STUDY]['results']=token
    print(URL+token,flush=True)
    print("Verified in",round(time.perf_counter()-stamp,1),"seconds",flush=True)


if __name__=='__main__':
    main()
