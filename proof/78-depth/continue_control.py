"""One control path across an irregular head, a rigged head and a body."""
from common import np,HERE,ROOT,CACHE,read,sha,save
from depth import continuation
from depth.rays import face_geometry,digest
from depth.evaluate import all_pass
from clay import continuation as portrait
from clay.rig import model,export
from clay.fit import safety
from clay.verify import Rig
from clay.depth_fit import Recipe
from control import MAIN,DEST,score,head,roundtrip
from dataclasses import asdict
from scipy import sparse
import body,free,sys

FOLDER=DEST/'continuation'
JOINT=False
LIMITS=read(HERE/'tolerances.json')['limits']


def manifest():
    return dict(search=sha(ROOT/'pipeline/depth/continuation.py'),
        adapter=sha(ROOT/'pipeline/clay/continuation.py'),
        protocol=sha(HERE/'continuation-protocol.md'),program=sha(HERE/'continue_control.py'),
        scores=sha(HERE/'tolerances.json'),recipe=asdict(Recipe()))


def check(history):
    initial=np.asarray(list(history[0]['before'].values()))
    previous=initial.sum()
    for step in history:
        if 'system' in step:
            system=step['system']
            before=np.asarray(list(step['before'].values()))
            assert system['regularisation']==before.max()
            assert np.isclose(before.sum(),previous)
        if 'after' in step:
            values=np.asarray(list(step['after'].values()))
            assert (values<=initial).all() and values.sum()<previous
            previous=values.sum()


def run(v,t,views,maps,span,ids):
    _,area=face_geometry(v,t)
    mass=np.bincount(t.ravel(),weights=(area/3.).repeat(3),minlength=len(v))
    K=sparse.diags(mass[ids]*Recipe().screen)
    opts=portrait.channels(LIMITS,span)
    p,log=continuation.solve(v,t,views,maps,channels=opts,prior=K,joint_descent=JOINT)
    check(log)
    print(len(v),'vertices',len(views),'views',len(log),'steps',log[-1].get('system',{}).get('regularisation'))
    return p,log


def simple():
    # Keep one policy for every run, including the conflict. Do not switch
    # to the alternative width offered by control.head on that input.
    def attempt(v,t,views,maps,**kwargs):
        return run(v,t,views,maps,62.5,np.arange(len(v)))
    head(solver=attempt,dest=FOLDER,prefix='continuation-')
    assert read(FOLDER/'precision.json')==read(DEST/'precision.json')
    result=read(FOLDER/'head.json')
    result['design']=manifest()
    save(FOLDER/'head.json',result)


def hm():
    case={}
    body,v,t,views,_,target,pick=free.problem(case)
    file=DEST/'free-precision.json'
    measured=read(file)
    assert measured['source']==dict(goal=digest(target),start=digest(v),basis=digest(pick),
        maps={o.name:dict(camera=o.camera.record(),z=digest(o.z),valid=digest(o.valid)) for o in views})
    eligible=views[:-1]
    result=dict(design=manifest(),precision=sha(file),start=score(v,t,views,measured['precision']))
    assert not all_pass(result['start'],MAIN)
    skin=case['skin']
    answer,detail=portrait.fit(body,v,skin,t,eligible,case['span'],LIMITS,joint_descent=JOINT)
    assert detail['basis']==digest(pick) and tuple(detail['primary'])==MAIN
    check(detail['steps'])
    joints,parts=model(body)
    parts[0].v=answer
    out=CACHE/'continuation-hm.glb'
    export(out,joints,parts)
    back,actual=Rig(out).parts['Skin']
    assert np.array_equal(actual,skin)
    result.update(solve=detail,safety=safety(v,back,skin),glb=sha(out),
        exported=score(back,t,views,measured['precision']))
    steady,_=portrait.fit(body,target,skin,t,eligible,case['span'],LIMITS,joint_descent=JOINT)
    result['correctInputMaxMotion']=float(abs(steady-target).max())
    print(detail['controls'],'controls',len(detail['steps']),'steps','fixed',result['correctInputMaxMotion'])
    for k,row in result['exported'].items():
        d=row['depth']
        print(' ',k,d['agreeing'],'/',d['valid'],'max',d['worstObserved'],'tolerance',d['tolerance'])
    save(FOLDER/'hm.json',result)
    assert all_pass(result['exported'],[*MAIN,'held']) and result['correctInputMaxMotion']==0 and result['safety']['ok']


def whole():
    v,t,captures,maps,report,ids,axes,amps,target,_=body.problem()
    file=DEST/'body-precision.json'
    data=read(file)
    assert data['start']==digest(v) and data['goal']==digest(target)
    assert data['triangles']==digest(t) and data['controls']==digest(ids)
    assert data['views']=={k:o.record() for k,o in captures.items()}
    report.update(design=manifest(),precision=sha(file),start=score(v,t,captures.values(),data['limits']))
    assert not all_pass(report['start'],MAIN)
    groups=dict(four=MAIN,five=(*MAIN,'extra'),mixed=tuple(captures))
    for label,group in groups.items():
        obs=[captures[k] for k in group]
        p,steps=run(v,t,obs,maps,.0625,ids)
        (out,tri),code=roundtrip('continuation-body-'+label,1000*p,t)
        assert np.array_equal(tri,t)
        out*=.001
        fixed=run(target,t,obs,maps,.0625,ids)[0]
        changes=np.sum(axes[ids]*(out[ids]-v[ids]),axis=1)
        result=score(out,tri,captures.values(),data['limits'])
        report['fits'][label]=dict(export=code,unchanged=float(abs(fixed-target).max()),
                         steps=steps,recovered=changes[-2:],rays=result)
        print(label,'hidden and close in m',changes[-2:],'all rays',[(k,d['depth']['agreeing'],
                                                                     d['depth']['valid']) for k,d in result.items()])
    save(FOLDER/'body.json',report)
    for name,group in groups.items():
        row=report['fits'][name]
        assert row['unchanged']==0. and all_pass(row['rays'],group)
        assert all(not row['rays'][k]['passed'] for k in captures if k not in group)


if __name__=='__main__':
    FOLDER.mkdir(exist_ok=True)
    for key in sys.argv[1:] or ['simple','head','body']:
        dict(simple=simple,head=hm,body=whole)[key]()
