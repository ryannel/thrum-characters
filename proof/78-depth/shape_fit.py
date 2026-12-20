"""Study adapter for projection refinement using the unchanged export and safety gate."""
from time import monotonic
from unittest.mock import patch
import sys
from common import np,HERE,ROOT,CACHE,read,sha,save
from clay import balance,continuation
from clay.verify import Rig
from sculpt import finish
from depth import retention
from turnaround import contours
from turnaround.fields import measurement
from turnaround.workflow import compare
from paired_balance import certify
from render import Source
from trace import surface,profile
import mutual_fit,profiles
from profile_report import evaluate_close


def path(name,kind):
    return CACHE/name/'contours'/kind/'clay.glb'


def design():
    return {str(p.relative_to(ROOT)):sha(p) for p in (HERE/'shape_fit.py',ROOT/'pipeline/turnaround/contours.py',
            ROOT/'pipeline/clay/balance.py',HERE/'tolerances.json')}


def records(name,kind):
    file=path(name,kind)
    record=read(HERE/name/'contours'/(kind+'.json'))
    checked=read(file.with_name('report.json'))
    sweep=record['sweep']
    assert record['design']==design() and record['parent']==checked['parent']==sha(mutual_fit.path(name,kind))
    assert record['checked']==checked and checked['contours'] and checked['safety']['ok'] and checked['after']['clear']
    assert sha(file)==checked['sha256']==record['glb']==sweep['glb'] and sweep['passed']
    assert all(c['lost']==0 for c in record['coverage'].values())
    return file,record,checked,sweep


def run(name,kind):
    start=monotonic()
    policy=design()
    s=Source(name,kind)
    limits=read(HERE/'tolerances.json')['limits']
    parent=mutual_fit.path(name,kind)
    folder=HERE/name/'contours'
    out=path(name,kind)
    print(name,kind,'from',sha(parent))
    _,span,_,body,*_=finish.inputs(parent,s.cal)
    v,t=Rig(parent).parts['Skin']
    proposed,steps=contours.proposal(body,v,t,s.fixture.cut,s.native,s.raw,span,limits)
    print('Displacement',np.linalg.norm(proposed-v,axis=1).max())
    retain=retention.retain
    def restore(v,trial,t,stream,radius,*,store):
        return retain(v,trial,t,stream,radius/2,store=store)
    with patch.object(continuation,'fit',return_value=(proposed,steps)),patch.object(retention,'retain',restore):
        fit=balance.fit(s.path,s.cal,s.native,parent,out,limits,joint=True)
    fit.update(joint=False,contours=True)
    for trial in fit['trials']:
        trial['reach']/=2
    save(out.with_name('report.json'),fit)
    section=surface(*Rig(out).parts['Skin'])
    print('Export',sha(out),'width',profile(section),'gain',fit['trials'][-1]['gain'])
    sweep=certify(out)
    assert sweep['passed'] and sweep['glb']==sha(out)
    line=profiles.compare(s,{'contours':out})
    save(folder/(kind+'-outlines.json'),line)
    old,new=[s.fixture.geometry(p)[0] for p in (parent,out)]
    counts={}
    for key in s.views:
        o=measurement(s.native,key,s.raw)
        a=o.render(*old)[0]>=0
        b=o.render(*new)[0]>=0
        counts[key]=dict(lost=int((o.valid&a&~b).sum()),gained=int((o.valid&~a&b).sum()))
        assert not counts[key]['lost'],(key,counts[key])
    result=compare(out,s.reg,s.cal,s.raw,s.native,limits)
    prior=read(HERE/name/'mutual'/(kind+'-scores.json'))
    for k in ('limits','calibration','evidence'):
        assert prior[k]==result[k]
    for key in s.views:
        a,b=[r['views'][key] for r in (prior,result)]
        assert counts[key]['gained']==b['depth']['covered']-a['depth']['covered']
        print('Change',key,*[round(100*(b[k]['within']-a[k]['within']),4) for k in ('depth','local','fine')])
    if kind=='direct':
        evaluate_close(name,out,folder='contours')
    save(folder/(kind+'-scores.json'),result)
    save(folder/(kind+'.json'),dict(published=False,design=policy,glb=sha(out),source=kind,checked=fit,
             parent=sha(parent),section=section,sweep=sweep,coverage=counts))
    records(name,kind)
    print('Verified',name,kind,'after',round(monotonic()-start,2),'seconds')


if __name__=='__main__':
    for job in sys.argv[1:]:
        run(*job.split('/'))
