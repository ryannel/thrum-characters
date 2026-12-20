"""Hold the joint operator fixed while changing camera count or sheet.

Four-view runs keep the other six measurements entirely outside both the
proposal and retention steps. A separate ten-view run uses just the original
atlas to compare with the replacement. Both have an unused close camera.
"""
from common import HERE,CACHE,read,sha,np,save
from clay import balance,score
from clay.verify import Rig
from compare import check_export,score_file,BANDS
from continue_control import check
from mutual_fit import design
from paired_balance import certify
from render import Source
from trace import surface,profile
from turnaround.fields import measurement
from turnaround.workflow import compare
import profiles,sys,time

CASES={'four':('saved','four-checked',4),'directFour':('direct','directFour-checked',4),
       'solo':('solo','solo-checked',10)}
PROGRAM=HERE/'joint_inputs.py'


def path(name,case):
    return CACHE/name/'joint-inputs'/case/'clay.glb'


def result(name,case):
    return HERE/name/'mutual'/(case+'-inputs.json')


def held(s,file,baseline,limits):
    """Use a new fixture with the *same* original close reference in both conditions."""
    fixed=Source(s.name,'saved')
    k='front'
    view=measurement(fixed.native,k,fixed.raw,normals=True)
    mask=fixed.domain(k)[0]
    roi=score.windows(view,fixed.fixture,mask)
    previous=score.measure(view,fixed.fixture.geometry(check_export(s.name,baseline)),mask,roi,
                           limits,fixed.fixture.span)[0]
    if baseline=='solo-checked':
        reference=read(score_file(s.name,'saved',baseline))['views'][k]
        assert all(previous[b]==reference[b] for b in BANDS)
    row=score.measure(view,fixed.fixture.geometry(file),mask,roi,limits,fixed.fixture.span)[0]
    return dict(view=row,before=previous,calibration=sha(fixed.cal/'cameras.json'),evidence=sha(fixed.native/'registration.json'))


def run(name,case):
    start=time.monotonic()
    target,baseline,count=CASES[case]
    old=read(score_file(name,target,baseline))
    s=Source(name,target)
    parent=check_export(name,baseline)
    out=path(name,case)
    print(name,case,'parent',sha(parent),count,'views',flush=True)
    rules=design()
    limits=read(HERE/'tolerances.json')['limits']
    assert old['glb']==sha(parent) and limits==old['limits']
    fit=balance.fit(s.path,s.cal,s.native,parent,out,limits,count=count,joint=True)
    active=set(s.main)
    if s.close:
        active.add('front')
    assert set(fit['used'])==(active if count==4 else set(s.views))
    assert set(fit['steps'][0]['primary'])==active
    steps=fit['steps'][0]['steps']
    check(steps)
    for row in steps:
        if 'system' in row:
            assert set(row['system']['views'])==set(fit['used'])
    assert fit['parent']==sha(parent) and fit['sha256']==sha(out)
    assert fit['after']['clear'] and fit['safety']['ok'] and fit['joint'] and not fit['published']
    motion=certify(out)
    assert motion['passed'] and motion['glb']==sha(out)
    section=surface(*Rig(out).parts['Skin'])
    print('Width',profile(section),'accepted',sum('accepted' in r for r in steps),flush=True)
    stats=compare(out,s.reg,s.cal,s.raw,s.native,limits)
    assert all(stats[k]==old[k] for k in ('calibration','evidence','limits'))
    a,b=[s.fixture.geometry(p)[0] for p in (parent,out)]
    added={}
    for key in s.views:
        o=measurement(s.native,key,s.raw)
        previous=o.render(*a)[0]>=0
        current=o.render(*b)[0]>=0
        new=int((o.valid&current&~previous).sum())
        lost=int((o.valid&previous&~current).sum())
        assert new-lost==stats['views'][key]['depth']['covered']-old['views'][key]['depth']['covered']
        if key in fit['used']:
            assert not lost
        added[key]=dict(gained=new,lost=lost,used=key in fit['used'])
    doc=dict(program=sha(PROGRAM),design=rules,used=count,source=target,parent=baseline,
             checked=fit,sweep=motion,section=section,scores=stats,coverage=added,
             profiles=profiles.compare(s,{'joint':out}))
    if not s.close:
        doc['held']=held(s,out,baseline,limits)
        print('Held depth',doc['held']['view']['depth']['within'],flush=True)
    save(result(name,case),doc)
    print(name,case,sha(out),'elapsed',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    for job in sys.argv[1:]:
        run(*job.split('/'))
