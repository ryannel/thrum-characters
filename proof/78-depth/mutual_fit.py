"""Second direction rule with identical risk ceilings and original export validation."""
from common import np,HERE,ROOT,CACHE,read,sha,save
from depth import continuation as core
from depth.rays import digest
from clay import continuation as adapter
from clay.verify import Rig
from paired_balance import certify,METHODS
from compare import check_export
from render import Source
from clay import balance,registration,depth_fit
from turnaround.workflow import compare
from chord_fit import coverage
from trace import surface,profile
from profiles import compare as outlines
from profile_report import evaluate_close
from continue_control import check
from continue_fit import design as base
from time import monotonic
import sys


def design():
    return dict(previous=base(),package=sha(ROOT/'pipeline/clay/balance.py'),study=sha(HERE/'mutual_fit.py'),
                rule='If a channel would rise, maximise the minimum cosine in the quadratic metric.')


def path(name,kind):
    return CACHE/name/'mutual'/kind/'clay.glb'


def run(name,kind):
    start=monotonic()
    policy=design()
    s=Source(name,kind)
    limits=read(HERE/'tolerances.json')['limits']
    length=limits['local']['sigmaSpan']*s.fixture.span
    label=METHODS[kind]+'-checked'
    source=check_export(name,label)
    out=path(name,kind)
    print(name,kind,'from',sha(source),'support correction mm',length,flush=True)
    fit=balance.fit(s.path,s.cal,s.native,source,out,limits,joint=True)
    assert fit['joint'] and all(row['reach']==length for row in fit['trials'])
    raw,_,_,panels,reg=registration.load(s.path,s.cal)
    ref=dict(views=depth_fit.observations(raw,panels,reg,10,depth_fit.Recipe(),None,s.native),
             channels=adapter.channels(limits,reg['span']))
    assert (fit['sha256']==sha(out) and fit['after']['clear'] and fit['published'] is False
            and fit['safety']['ok'] and fit['parent']==sha(source))
    log=fit['steps'][0]
    check(log['steps'])
    final=Rig(out)
    v,t=final.parts['Skin']
    prior=Rig(source).parts['Skin'][0]
    assert log['initial']==digest(prior)
    print('Exported',name,kind,'steps',len(log['steps']),'moved',
          np.linalg.norm(v-prior,axis=1).max(),'controls',log['controls'],flush=True)
    section=surface(v,t)
    packed={}
    first=log['steps'][0]['before']
    for o in ref['views']:
        if o.name not in first:
            continue
        after=core.risk(v,s.fixture.cut,o,ref['channels'],occluder=final.parts['Eyes'])[0]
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
        evaluate_close(name,out,folder='mutual')
    doc=dict(published=False,design=policy,glb=sha(out),source=kind,checked=fit,parent=sha(source),
             section=section,sweep=sweep,coverage=record,packed=packed)
    folder=HERE/name/'mutual'
    save(folder/(kind+'-outlines.json'),outlines(s,{'mutual':out}))
    save(folder/(kind+'-scores.json'),result)
    save(folder/(kind+'.json'),doc)
    print('Verified',name,kind,'after',round(monotonic()-start,2),'seconds',flush=True)


if __name__=='__main__':
    for job in sys.argv[1:]:
        run(*job.split('/'))
