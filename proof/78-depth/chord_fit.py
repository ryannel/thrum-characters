"""One sealed directional relief test, with two rejected Orla trials.

The earlier experimental adapter remains untouched. Add the chord rows
only in this offline process. No new camera, mask or calibration.
"""
import argparse
from datetime import datetime,timezone
from itertools import chain
from time import monotonic
from unittest.mock import patch
from common import HERE,ROOT,CACHE,read,sha,np,save
from compare import check_export
from trace import surface,profile
from paired_balance import seal as previous,certify,METHODS
from profile_report import evaluate_close
from render import Source
from revisions import balance
from clay import depth_fit,score
from clay.verify import Rig
from sculpt import finish
from depth import chords,relative
from turnaround.workflow import compare
from turnaround.fields import measurement
from profiles import compare as outlines

SEAL = HERE/'chords-design.json'
PRIOR = {'cage':'chord-pilot','coupled':'chord-limited','guarded':'chord-guard'}


def design():
    previous()
    return dict(base=sha(HERE/'balance-design.json'),limits=sha(HERE/'tolerances.json'),
        code={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'pipeline/depth/chords.py',HERE/'chord_fit.py')},
        scope='Three Orla saved pilots. Transfer only the guarded method. All people previously studied.',
        roles={'cage':'During the joint and subdivision fits',
               'coupled':'In the additional joint pass preserving native coverage',
               'guarded':'As coupled, adding an interval-dependent movement penalty'})


def verify(seal=False):
    policy = design()
    if seal and not SEAL.exists():
        save(SEAL,dict(utc=datetime.now(timezone.utc).isoformat(),design=policy))
    if policy!=read(SEAL)['design']:
        raise ValueError('Different directional constraints or base')
    return policy


def path(name,kind,role='guarded'):
    return CACHE/name/'chords'/kind/role/'clay.glb'


def solve(s,role,parent,file,limits):
    records = []
    def extra(v,t,views,maps,pr,eyes,original=None):
        row = {}
        yield from chords.constraints(v,t,views,maps,pr,occluder=eyes,stats=row,original=original)
        records.append(row)
        print('Step',len(records),'active',sum(r['active'] for r in row.values()),
              'energy',sum(r['energy'] for r in row.values()),flush=True)
    if role=='cage':
        original_rows = depth_fit.rim_rows
        def rims(v,t,panels,maps,span,recipe,blur,packed,log,occluder):
            yield from original_rows(v,t,panels,maps,span,recipe,blur,packed,log,occluder)
            if panels:
                pr = relative.Precision(limits['depth']['toleranceSpan']*span,
                                    tuple((r,tol) for _,r,tol in score.band_spec(limits,span)))
                yield from extra(v,t,list(packed.values()),maps,pr,occluder)
        raw = file.parent/'raw'/'clay.glb'
        with patch.object(depth_fit,'rim_rows',rims):
            depth_fit.fit(s.path,s.cal,raw,native=s.native)
        fit = finish.fit(raw,s.cal,file)
    else:
        increment = relative.increment
        first = Rig(parent).parts['Skin'][0] if role=='guarded' else None
        def update(v,t,views,maps,pr,**kw):
            rows = extra(v,t,views,maps,pr,kw.get('occluder'),first)
            kw['constraints'] = chain(kw.get('constraints',()),rows)
            return increment(v,t,views,maps,pr,**kw)
        with patch.object(relative,'increment',update):
            fit = balance.fit(s.path,s.cal,s.native,parent,file,limits)
    return fit,records

def coverage(s,method,file,result):
    geom = s.fixture.geometry(file)[0]
    totals = {}
    for key,b in result['views'].items():
        v = measurement(s.native,key,s.raw)
        seen = v.render(*geom)[0]>=0
        old = np.isfinite(s.values(key,method,'renderedMm'))
        a = s.report(method,key)
        assert all(b[k]['valid']==a[k]['valid'] and b[k]['tolerance']==a[k]['tolerance']
                   for k in ('depth','local','fine'))
        new = int((v.valid&~old&seen).sum())
        lost = int((v.valid&old&~seen).sum())
        totals[key] = dict(gained=new,lost=lost)
        assert new-lost==b['depth']['covered']-a['depth']['covered']
        print('Coverage',key,'gained',new,'lost',lost,flush=True)
    return totals


def run(name,kind,role,check_pilot=False):
    if role!='guarded' and (name,kind)!=('orla','saved'):
        raise ValueError('Pilots on one set only')
    policy = verify()
    file = path(name,kind,role)
    print('Trial',name,kind,role,flush=True)
    method = METHODS[kind]+'-checked'
    parent = check_export(name,method)
    s = Source(name,kind)
    limits = read(HERE/'tolerances.json')['limits']
    start = monotonic()
    work = HERE/name/'chords'
    key = kind if role=='guarded' else role
    fit,data = solve(s,role,parent,file,limits)
    print('Fit',round(monotonic()-start,1),sha(file),flush=True)
    assert fit['sha256']==sha(file) and fit['after']['clear'] and fit['published'] is False
    if check_pilot:
        before = CACHE/name/PRIOR[role]/kind
        assert sha(file)==sha(before/'checked/clay.glb')
        print('Identical to pilot',flush=True)
    section = surface(*Rig(file).parts['Skin'])
    print('Width',profile(section),flush=True)
    sweep = certify(file)
    assert sweep['passed'] and sweep['glb']==sha(file)
    result = compare(file,s.reg,s.cal,s.raw,s.native,limits)
    if check_pilot:
        assert result==read(before/'scores.json')
        print('Identical camera measurements',flush=True)
    record = coverage(s,method,file,result)
    if role!='cage':
        assert all(r['lost']==0 for r in record.values())
    if kind=='direct':
        evaluate_close(name,file,folder='chords')
    report = dict(published=False,design=policy,glb=sha(file),role=role,source=kind,checked=fit,
                  parent=sha(parent),section=section,sweep=sweep,coverage=record,terms=data)
    save(work/(key+'-outlines.json'),outlines(s,{role:file}))
    save(work/(key+'-scores.json'),result)
    save(work/(key+'.json'),report)
    print('Total',round(monotonic()-start,1),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks',nargs='*')
    parser.add_argument('--seal',action='store_true')
    parser.add_argument('--check-pilot',action='store_true')
    args = parser.parse_args()
    verify(args.seal)
    for task in args.tasks:
        run(*task.split('/'),check_pilot=args.check_pilot)
