"""Falsification controls for exact camera locks on a closed body."""
import argparse
import time
from h3_closure import (HOME, HERE, read, read_build, atomic, encode)
from h3_orbit_replay import build_order, CONTRACT, RUN, validate
from h3_ordered import run, score_report, audit
from h3_hold import compare
import h3_check_regions


ORDERS={
    'lowfirst':'front left45 low left right45 rear',
    'sidefirst':'front left45 left right45 rear low',
}
CASES={'early':('lowfirst','paired'),'late':('sidefirst','paired'),'rounded':('sidefirst','dome')}
RESULT=RUN/'counterviews.json'


def orders():
    cfg=read(CONTRACT)
    validate(cfg)
    book=read(HERE/'h3-turns.json')
    if sorted(ORDERS['lowfirst'].split())!=sorted(ORDERS['sidefirst'].split()):
        raise ValueError('Compare the same photographs')
    return {k:build_order(dict(cfg,**{k:v.split()}),book,k) for k,v in ORDERS.items()}


def review(results):
    films={}
    for name,(series,shape) in CASES.items():
        trial=results[name]
        ids=trial['builds']
        expected=read(RUN/(series+'.json'))
        proof=audit.audit(ids)
        if trial['proof']!=proof.pop('retained'):
            raise ValueError('Changed first hits after reload')
        steps=[]
        for i,k in enumerate(ids,1):
            row=read_build(HOME,k)
            stage=row['diagnostic']['stage']
            controls=row['sequence']['control']
            if (row['sequence']['profile']!=shape or row['settings']['pair']!=trial['settings']
                    or row['cameraParent']!=expected['builds'][stage['view']]
                    or [f['job'] for f in row['frames'] if f['used']]!=expected['order'][:i]):
                raise ValueError('Changed inputs or camera order')
            steps.append(dict(build=k,view=stage['view'],held=score_report(row['stats']['views'],controls),
                              incoming=score_report(row['stats']['views'],[stage['view']])))
        films[name]=dict(steps=steps,proof=proof)
    tokens={k:f['steps'][-1]['build'] for k,f in films.items()}
    return dict(order=films,common=compare(tokens),regions=h3_check_regions.compare(tokens))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--plan',action='store_true')
    args=parser.parse_args()
    print('Orla only · saved photographs · zero requests, retries or rental',flush=True)
    if args.plan:
        for name,value in ORDERS.items():print(name,value)
        return
    start=time.monotonic()
    if args.check:
        archive=read(RESULT)
        if archive['report']!=review(archive['trials']):
            raise ValueError('Different comparisons after reload')
    else:
        sequence=orders()
        trials={k:run(sequence[order],shape=method) for k,(order,method) in CASES.items()}
        archive=dict(trials=trials,report=review(trials))
        atomic(RESULT,encode(archive))
    print(archive['report']['common'],round(time.monotonic()-start,1),'seconds')


if __name__=='__main__':
    main()
