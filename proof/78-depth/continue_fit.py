"""Paired validation of the same continuation on a checked portrait export."""
from common import np,HERE,ROOT,CACHE,read,sha,save
from depth import retention,envelope
from depth.rays import digest
from depth.continuation import risk
from clay import continuation as solver
from clay.verify import Rig
from paired_balance import certify,METHODS
from compare import check_export
from render import Source
from revisions import balance
from unittest.mock import patch
from turnaround.workflow import compare
from chord_fit import coverage
from trace import surface,profile
from profiles import compare as outlines
from profile_report import evaluate_close
from continue_control import manifest,check,FOLDER
from experiment import verify
from time import monotonic
import sys


def design():
    verify()
    settings=manifest()
    for k in ('head','hm','body'):
        sample=read(FOLDER/(k+'.json'))
        if sample['design']!=settings:
            raise ValueError('Different clean calculation')
    return dict(control=settings,fit=sha(HERE/'continue_fit.py'),
        package=sha(HERE/'revisions/balance.py'),restore=sha(ROOT/'pipeline/depth/retention.py'))


def path(name,kind):
    return CACHE/name/'continuation'/kind/'clay.glb'


def run(name,kind):
    start=monotonic()
    policy=design()
    s=Source(name,kind)
    limits=read(HERE/'tolerances.json')['limits']
    length=limits['local']['sigmaSpan']*s.fixture.span
    label=METHODS[kind]+'-checked'
    source=check_export(name,label)
    out=path(name,kind)
    ref={}
    def propose(body,vertex,skin,eyes,faces,panels,views,span,limits):
        v,report=solver.fit(body,vertex,skin,faces,views,span,limits,occluder=eyes)
        check(report['steps'])
        ref.update(views=views,channels=solver.channels(limits,span))
        print('Proposal',name,kind,'steps',len(report['steps']),'moved',
              np.linalg.norm(v-vertex,axis=1).max(),'controls',report['controls'],flush=True)
        return v,[report]
    def restore(v,trial,t,stream,radius,*,store):
        return retention.retain(v,trial,t,stream,length,store=store)
    print(name,kind,'from',sha(source),'support correction mm',length,flush=True)
    with patch.object(balance,'proposal',propose),patch.object(envelope,'retain',restore):
        fit=balance.fit(s.path,s.cal,s.native,source,out,limits)
    for r in fit['trials']:
        r['reach']=length
    assert (fit['sha256']==sha(out) and fit['after']['clear'] and fit['published'] is False
            and fit['safety']['ok'] and fit['parent']==sha(source))
    log=fit['steps'][0]
    final=Rig(out)
    v,t=final.parts['Skin']
    prior=Rig(source).parts['Skin'][0]
    assert log['initial']==digest(prior)
    section=surface(v,t)
    packed={}
    first=log['steps'][0]['before']
    for o in ref['views']:
        if o.name not in first:
            continue
        after=risk(v,s.fixture.cut,o,ref['channels'],occluder=final.parts['Eyes'])[0]
        packed[o.name]=dict(before=first[o.name],after=after,
                             protected=bool(np.all(np.array(after)<=first[o.name])))
        print(o.name,'packed cost changes',np.round(np.array(after)-first[o.name],6))
    print('Export',sha(out),'width',profile(section),'gain',fit['trials'][-1]['gain'],flush=True)
    sweep=certify(out)
    assert sweep['passed'] and sweep['glb']==sha(out)
    result=compare(out,s.reg,s.cal,s.raw,s.native,limits)
    record=coverage(s,label,out,result)
    assert all(c['lost']==0 for c in record.values())
    baseline=s.reports[label]
    for k in ('limits','calibration','evidence'):
        assert baseline[k]==result[k]
    for key in s.views:
        print('Change',key,*[round(100*(result['views'][key][k]['within']-baseline['views'][key][k]['within']),4)
                            for k in ('depth','local','fine')],flush=True)
    if kind=='direct':
        evaluate_close(name,out,folder='continuation')
    doc=dict(published=False,design=policy,glb=sha(out),source=kind,checked=fit,parent=sha(source),
             section=section,sweep=sweep,coverage=record,packed=packed)
    folder=HERE/name/'continuation'
    save(folder/(kind+'-outlines.json'),outlines(s,{'continuation':out}))
    save(folder/(kind+'-scores.json'),result)
    save(folder/(kind+'.json'),doc)
    print('Verified',name,kind,'after',round(monotonic()-start,2),'seconds',flush=True)


if __name__=='__main__':
    for job in sys.argv[1:]:
        run(*job.split('/'))
