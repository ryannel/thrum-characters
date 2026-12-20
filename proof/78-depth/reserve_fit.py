"""Frozen follow-up to the directional experiment, using the original adapter."""
import argparse
from datetime import datetime,timezone
from time import monotonic
from unittest.mock import patch
from common import HERE,ROOT,CACHE,read,sha,np,save
from compare import check_export
from chord_fit import verify as previous, solve, coverage
from paired_balance import certify,METHODS
from profile_report import evaluate_close
from render import Source
from trace import surface,profile
from profiles import compare as outlines
from depth import chords,retention,envelope
from clay.verify import Rig
from turnaround.workflow import compare

SEAL = HERE/'reserve-design.json'


def verify(seal=False):
    previous()
    settings = dict(prior=sha(HERE/'chords-design.json'),limits=sha(HERE/'tolerances.json'),
        code={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'pipeline/depth/retention.py',HERE/'reserve_fit.py')},
        experiment='One fine-band margin for earlier inliers. Screened correction at the broad relief length.',
        scope='Developed on the saved Orla inputs. Follow-up on previously studied sources. No new holdout.')
    if seal and not SEAL.exists():
        save(SEAL,dict(utc=datetime.now(timezone.utc).isoformat(),design=settings))
    if settings!=read(SEAL)['design']:
        raise ValueError('Different coverage experiment')
    return settings


def path(name,kind):
    return CACHE/name/'reserve'/METHODS[kind]/'clay.glb'


def run(name,kind):
    t0 = monotonic()
    policy = verify()
    s = Source(name,kind)
    limits = read(HERE/'tolerances.json')['limits']
    length = max(r.get('sigmaSpan',0) for r in limits.values())*s.fixture.span
    method = METHODS[kind]+'-checked'
    parent = check_export(name,method)
    file = path(name,kind)
    def restore(v,trial,t,stream,radius,*,store):
        return retention.retain(v,trial,t,stream,length,store=store)
    print(name,kind,'from',sha(parent),'propagation mm',length,flush=True)
    with patch.object(chords,'constraints',retention.constraints),patch.object(envelope,'retain',restore):
        fit,terms = solve(s,'guarded',parent,file,limits)
    for row in fit['trials']:
        row['reach'] = length
    assert (fit['sha256']==sha(file) and fit['after']['clear'] and fit['published'] is False
            and fit['safety']['ok'] and fit['parent']==sha(parent))
    sweep = certify(file)
    assert sweep['passed'] and sweep['glb']==sha(file)
    section = surface(*Rig(file).parts['Skin'])
    print('Export',sha(file),'width',profile(section),'gain',fit['trials'][-1]['gain'],flush=True)
    result = compare(file,s.reg,s.cal,s.raw,s.native,limits)
    record = coverage(s,method,file,result)
    assert all(c['lost']==0 for c in record.values())
    baseline = s.reports[method]
    for k in ('limits','calibration','evidence'):
        assert baseline[k]==result[k]
    for key in s.views:
        print('Change',key,*[round(100*(result['views'][key][k]['within']-baseline['views'][key][k]['within']),4)
                            for k in ('depth','local','fine')],flush=True)
    if kind=='direct':
        evaluate_close(name,file,folder='reserve')
    doc = dict(published=False,design=policy,glb=sha(file),role='reserve',source=kind,checked=fit,
               parent=sha(parent),section=section,sweep=sweep,coverage=record,terms=terms)
    folder = HERE/name/'reserve'
    save(folder/(kind+'-outlines.json'),outlines(s,{'reserve':file}))
    save(folder/(kind+'-scores.json'),result)
    save(folder/(kind+'.json'),doc)
    print('Verified',name,kind,'after',round(monotonic()-t0,2),'seconds',flush=True)


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--seal',action='store_true')
    args.add_argument('tasks',nargs='*')
    opts = args.parse_args()
    verify(opts.seal)
    for job in opts.tasks:
        run(*job.split('/'))
