"""One steep surface, two sheets and a full cage with genuine occlusions."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from common import np,HERE,ROOT,CACHE,read,sha,save
from depth import fusion,optimize,occlusion
from depth.camera import Camera
from depth.rays import View,digest
from depth.evaluate import all_pass
from control import score,MAIN,DEST
from clay.rig import model,export
from clay.verify import Rig
from clay.depth_fit import Recipe
from crossing_terms import Audit
from free import problem
from experiment import verify
import crossings


def fixture():
    # The control has no anatomical readouts, only actual sensor rays.
    return Audit(SimpleNamespace(name='calibrated',raw=dict(views={})),exclude=True)


def sheet(x,z):
    n=len(x)
    v=np.c_[np.repeat(x,2),np.tile([1.37,-12.1],n),np.repeat(z,2)]
    base=2*np.arange(n-1)[:,None]
    t=np.stack([base+[0,1,2],base+[1,3,2]],axis=1).reshape(-1,3)
    return v,t


def compare():
    v,t=sheet([-1.,3.8,5.2,12.],[19.,19.,-2.,-2.])
    a,b=sheet([-1.,4.4],[21.,15.6])
    c,d=sheet([-1.,12.],[1.,1.])
    cam=Camera(np.eye(3),1.,[0.,0.,0.])
    valid=np.ones((10,11),bool)
    sensor=View('sensor',cam,np.where(np.indices(valid.shape)[1]<=5,16.,1.),valid)
    rows={}
    for key,p,f in [('slope',v,t),('separate',np.vstack([a,c]),np.vstack([b,d+4]))]:
        h,bar,z=sensor.render(p,f)
        assert np.all(h>=0)
        np.testing.assert_allclose(z[:,4:6],np.tile([16.,1.],(10,1)),atol=2.e-5)
        audit=fixture()
        audit.vertices=p
        audit.faces=f
        audit.stats={}
        audit.adjacent=crossings.neighbors(f)
        maps=fusion.basis(np.tile([1.,0.,0.],(len(p),1)))
        params=(p,f,sensor,maps,2.,1.)
        previous=list(occlusion.constraints(*params))
        next_rows=list(audit.scan(*params))
        assert len(next_rows)==len(previous)==1
        M,goal,w=previous[0]
        trial,y,weight=next_rows[0]
        assert (M!=trial).nnz==0 and np.array_equal(y,goal)
        assert (w>0).all() and (goal>0).all()
        before=float(np.sum(w*goal**2))
        after=float(np.sum(weight*y**2))
        assert after==(0. if key=='slope' else before)
        rows[key]=dict(surface=p,faces=f,endpoints=z[:,4:6],before=before,after=after,
                       labels=dict(audit.stats['sensor']))
        print(key,'positive',len(w),'remaining',int(np.count_nonzero(weight)),'loads',before,after,flush=True)
    return rows


def run():
    verify()
    scenes=compare()
    body,v,t,obs,maps,target,pick=problem()
    limits=DEST/'free-precision.json'
    fixed=read(limits)
    assert fixed['source']==dict(goal=digest(target),start=digest(v),basis=digest(pick),
        maps={o.name:dict(camera=o.camera.record(),z=digest(o.z),valid=digest(o.valid)) for o in obs})
    bounds=fixed['precision']
    visible=obs[:-1]
    result=dict(precision=sha(limits),policy=sha(HERE/'crossings-protocol.md'),
         program=sha(HERE/'crossing_control.py'),controller=sha(ROOT/'pipeline/depth/optimize.py'),
         detector=sha(HERE/'crossings.py'),rows=sha(HERE/'crossing_terms.py'),scenes=scenes,
         controls=len(pick),start=score(v,t,obs,bounds))
    checker=fixture()
    recipe=Recipe()
    span=read(ROOT/'templates/recipe.json')['pupilSpanMm']
    def augmented(v,t,views,maps,settings,**kw):
        def rows():
            for o in views:
                yield from occlusion.constraints(v,t,o,maps,recipe.rejection*span,recipe.transitions*span)
        return checker.increment(v,t,views,maps,settings,constraints=rows(),**kw)
    with patch.object(fusion,'increment',augmented):
        recovered,steps=optimize.solve(v,t,visible,maps,iterations=20)
        result['unchanged']=np.max(abs(optimize.solve(target,t,visible,maps,iterations=1)[0]-target))
    result['steps']=steps
    result['lateral']=checker.log
    result['maximumPositionErrorMm']=np.linalg.norm(target-recovered,axis=1).max()
    joints,parts=model(body)
    parts[0].v=recovered
    file=CACHE/'crossings-control.glb'
    export(file,joints,parts)
    out,faces=Rig(file).parts['Skin']
    assert np.array_equal(faces,parts[0].t)
    result['exported']=score(out,t,obs,bounds)
    result['sha256']=sha(file)
    save(DEST/'crossings.json',result)
    for k,r in result['exported'].items():
        row=r['depth']
        print(k,row['agreeing'],row['valid'],'max',row['worstObserved'],'tolerance',row['tolerance'])
    print('Correct input moved',result['unchanged'])
    assert not all_pass(result['start'],MAIN)
    assert result['unchanged']==0. and all_pass(result['exported'],[*MAIN,'held'])


if __name__=='__main__':
    run()
