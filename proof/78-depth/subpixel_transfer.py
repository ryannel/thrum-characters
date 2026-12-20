"""Compare the two projected-edge implementations over a blind clean replay."""
from common import np,HERE,ROOT,CACHE,read,sha,save
from depth import scanline,fusion,optimize
from depth.rays import digest
from depth.evaluate import all_pass
from unittest.mock import patch
from control import score,MAIN,DEST
from clay.rig import model,export
from clay.verify import Rig
from clay.depth_fit import Recipe
from free import problem
from experiment import verify
import subpixel_steps


def run():
    verify()
    body,v,t,obs,maps,target,pick=problem()
    fixed=read(DEST/'free-precision.json')
    assert fixed['source']==dict(goal=digest(target),start=digest(v),basis=digest(pick),
        maps={o.name:dict(camera=o.camera.record(),z=digest(o.z),valid=digest(o.valid)) for o in obs})
    reference=read(DEST/'subpixel-control.json')
    bounds=fixed['precision']
    visible=obs[:-1]
    result=dict(precision=sha(DEST/'free-precision.json'),reference=sha(DEST/'subpixel-control.json'),
        program=sha(HERE/'subpixel_transfer.py'),module=sha(ROOT/'pipeline/depth/scanline.py'),
        controls=len(pick),start=score(v,t,obs,bounds),checks=[])
    recipe=Recipe()
    span=read(ROOT/'templates/recipe.json')['pupilSpanMm']
    solve=fusion.increment
    adjacent=scanline.adjacency(t)
    def augmented(v,t,views,maps,settings,**kw):
        report=[]
        result['checks'].append(report)
        def rows():
            for o in views:
                args=v,t,o,maps,recipe.rejection*span,recipe.transitions*span
                fresh=scanline.constraints(*args,neighbors=adjacent)
                earlier=subpixel_steps.rows(*args,adjacency=adjacent)
                for (M,d,w),(M0,d0,w0) in zip(fresh,earlier,strict=True):
                    eps=max(abs((M-M0).data).max(initial=0),abs(d-d0).max(),abs(w-w0).max())
                    assert eps<1.e-9,eps
                    report.append(dict(name=o.name,count=len(w),maxDifference=eps))
                    yield M,d,w
        answer=solve(v,t,views,maps,settings,constraints=rows(),**kw)
        print('Step',len(result['checks']),sum(x['count'] for x in report),
              'rows, max error',max((x['maxDifference'] for x in report),default=0.),flush=True)
        return answer
    with patch.object(fusion,'increment',augmented):
        recovered,steps=optimize.solve(v,t,visible,maps,iterations=20)
        result['unchanged']=np.max(abs(optimize.solve(target,t,visible,maps,iterations=1)[0]-target))
    result['steps']=steps
    joints,parts=model(body)
    parts[0].v=recovered
    file=CACHE/'scanline-control.glb'
    export(file,joints,parts)
    out,faces=Rig(file).parts['Skin']
    assert np.array_equal(faces,parts[0].t)
    result['exported']=score(out,t,obs,bounds)
    result['sha256']=sha(file)
    result['identical']=sha(file)==reference['sha256']
    save(DEST/'scanline.json',result)
    for k,r in result['exported'].items():
        row=r['depth']
        print(k,row['agreeing'],row['valid'],'max',row['worstObserved'],'tolerance',row['tolerance'])
    print('Correct input moved',result['unchanged'],'identical GLB',result['identical'])
    assert not all_pass(result['start'],MAIN)
    assert result['unchanged']==0. and all_pass(result['exported'],[*MAIN,'held'])


if __name__=='__main__':
    run()
