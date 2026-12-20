"""Keep the two edge changes separate on the same cold-start control."""
import sys
from unittest.mock import patch
from common import np,HERE,ROOT,CACHE,read,sha,save
from depth import fusion,optimize,scanline,occlusion
from depth.rays import digest
from depth.evaluate import all_pass
from control import score,MAIN,DEST
from clay.rig import model,export
from clay.verify import Rig
from clay.depth_fit import Recipe
from free import problem
from experiment import verify


def run(mode):
    if mode not in ('old','interior','integer'):
        raise ValueError(mode)
    body,v,t,obs,maps,target,pick=problem()
    fixed=read(DEST/'free-precision.json')
    assert fixed['source']==dict(goal=digest(target),start=digest(v),basis=digest(pick),
        maps={o.name:dict(camera=o.camera.record(),z=digest(o.z),valid=digest(o.valid)) for o in obs})
    visible=obs[:-1]
    result=dict(mode=mode,precision=sha(DEST/'free-precision.json'),program=sha(HERE/'subpixel_ablation.py'),
        module=sha(ROOT/'pipeline/depth/scanline.py'),controller=sha(ROOT/'pipeline/depth/optimize.py'),
        controls=len(pick),start=score(v,t,obs,fixed['precision']))
    recipe=Recipe()
    span=read(ROOT/'templates/recipe.json')['pupilSpanMm']
    solve=fusion.increment
    before=occlusion.transitions
    adjacent=scanline.adjacency(t)
    def augmented(v,t,views,maps,settings,**kw):
        def distances(o,h,z,width):
            projected=o.camera.project(v)
            for y,x,axis,sign,delta,quality in before(o,h,z,width):
                p=np.column_stack([x,y])
                q=p+np.eye(2,dtype=int)[axis]*sign[:,None]
                rim=scanline.locate(projected,t,adjacent,p,q,h[y,x],h[q[:,1],q[:,0]])
                i=rim.index
                if len(i):
                    yield y[i],x[i],axis,sign[i],rim.distance(delta),quality[i]
        def rows():
            for o in views:
                args=v,t,o,maps,recipe.rejection*span,recipe.transitions*span
                if mode=='old':
                    yield from occlusion.constraints(*args)
                elif mode=='interior':
                    with patch.object(occlusion,'transitions',distances):
                        yield from occlusion.constraints(*args)
                else:
                    with patch.object(scanline.Exit,'distance',lambda rim,d: d[rim.index]):
                        yield from scanline.constraints(*args,neighbors=adjacent)
        return solve(v,t,views,maps,settings,constraints=rows(),**kw)
    with patch.object(fusion,'increment',augmented):
        recovered,steps=optimize.solve(v,t,visible,maps,iterations=20)
        result['unchanged']=np.max(abs(optimize.solve(target,t,visible,maps,iterations=1)[0]-target))
    result['steps']=steps
    joints,parts=model(body)
    parts[0].v=recovered
    file=CACHE/('crossings-'+mode+'-control.glb')
    export(file,joints,parts)
    out,faces=Rig(file).parts['Skin']
    assert np.array_equal(faces,parts[0].t)
    result['exported']=score(out,t,obs,fixed['precision'])
    result['sha256']=sha(file)
    result['passed']=all_pass(result['exported'],[*MAIN,'held'])
    save(DEST/('crossings-'+mode+'-control.json'),result)
    for k,r in result['exported'].items():
        row=r['depth']
        print(mode,k,row['agreeing'],row['valid'],'max',row['worstObserved'],'tolerance',row['tolerance'],flush=True)
    print(mode,'Correct input moved',result['unchanged'],'passed',result['passed'],flush=True)
    assert not all_pass(result['start'],MAIN) and result['unchanged']==0.


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        run(arg)
