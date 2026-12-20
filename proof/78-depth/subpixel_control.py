"""Calibrated known-cage run using projected edges on fractional pixel steps."""
from unittest.mock import patch
from common import np,HERE,ROOT,CACHE,read,sha,save
from depth import fusion,optimize
from depth.camera import Camera
from depth.rays import View,digest
from depth.evaluate import all_pass
from control import score,MAIN,DEST
from clay.rig import model,export
from clay.verify import Rig
from clay.depth_fit import Recipe
from crossing_control import sheet
from free import problem
from experiment import verify
import crossings,subpixel_steps


def pair():
    a,b=sheet([-1.,4.4],[21.,15.6])
    c,d=sheet([-1.,12.],[1.,1.])
    v,t=np.vstack([a,c]),np.vstack([b,d+4])
    camera=Camera(np.eye(3),1.,[0.,0.,0.])
    valid=np.ones((10,11),bool)
    maps=fusion.basis(np.tile([1.,0.,0.],(len(v),1)))
    record=[]
    for sign in (-1,1):
        sensor=View('sensor',camera,np.where(np.indices(valid.shape)[1]<=4+sign,16.,1.),valid)
        log=[]
        M,z,w=list(subpixel_steps.rows(v,t,sensor,maps,2.,1.,log=log))[0]
        goal=.6 if sign>0 else -.4
        np.testing.assert_allclose(z,np.full_like(z,goal),rtol=0.,atol=5.e-7)
        assert np.all(w>0) and set(M.nonzero()[1])=={2,3}
        np.testing.assert_allclose(M@np.ones(len(v)),1.)
        record.append(dict(sign=sign,target=z,weight=w,log=log))
        print('Edge at 4.4. Shift',sign,'target',z[0],flush=True)
    return record


def run():
    verify()
    scenes=pair()
    body,v,t,obs,maps,target,pick=problem()
    limits=DEST/'free-precision.json'
    fixed=read(limits)
    assert fixed['source']==dict(goal=digest(target),start=digest(v),basis=digest(pick),
        maps={o.name:dict(camera=o.camera.record(),z=digest(o.z),valid=digest(o.valid)) for o in obs})
    bounds=fixed['precision']
    visible=obs[:-1]
    result=dict(precision=sha(limits),policy=sha(HERE/'crossings-protocol.md'),
         program=sha(HERE/'subpixel_control.py'),controller=sha(ROOT/'pipeline/depth/optimize.py'),
         detector=sha(HERE/'crossings.py'),rows=sha(HERE/'subpixel_steps.py'),scenes=scenes,
         controls=len(pick),start=score(v,t,obs,bounds))
    recipe=Recipe()
    span=read(ROOT/'templates/recipe.json')['pupilSpanMm']
    solve=fusion.increment
    history=[]
    adjacent=crossings.neighbors(t)
    def augmented(v,t,views,maps,settings,**kw):
        report=[]
        history.append(report)
        def rows():
            for o in views:
                yield from subpixel_steps.rows(v,t,o,maps,recipe.rejection*span,recipe.transitions*span,log=report,adjacency=adjacent)
        answer=solve(v,t,views,maps,settings,constraints=rows(),**kw)
        print('Step',len(history),'active',sum(r['positive'] for r in report),'old movement',
            sum(r['oldPixelMotion'] for r in report),'actual',sum(r['pixelMotion'] for r in report),flush=True)
        return answer
    with patch.object(fusion,'increment',augmented):
        recovered,steps=optimize.solve(v,t,visible,maps,iterations=20)
        result['unchanged']=np.max(abs(optimize.solve(target,t,visible,maps,iterations=1)[0]-target))
    result['steps']=steps
    result['lateral']=history
    result['maximumPositionErrorMm']=np.linalg.norm(target-recovered,axis=1).max()
    joints,parts=model(body)
    parts[0].v=recovered
    file=CACHE/'subpixel-control.glb'
    export(file,joints,parts)
    out,faces=Rig(file).parts['Skin']
    assert np.array_equal(faces,parts[0].t)
    result['exported']=score(out,t,obs,bounds)
    result['sha256']=sha(file)
    save(DEST/'subpixel-control.json',result)
    for k,r in result['exported'].items():
        row=r['depth']
        print(k,row['agreeing'],row['valid'],'max',row['worstObserved'],'tolerance',row['tolerance'])
    print('Correct input moved',result['unchanged'])
    assert not all_pass(result['start'],MAIN)
    assert result['unchanged']==0. and all_pass(result['exported'],[*MAIN,'held'])


if __name__=='__main__':
    run()
