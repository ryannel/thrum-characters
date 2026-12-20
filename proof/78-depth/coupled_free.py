"""Hold the free-cage controls and measured precision fixed for the coupled operator."""
from common import ROOT,CACHE,read,sha,save,np
from control import DEST,MAIN,score
from free import problem
from relative_control import solve,FOLDER
from clay.rig import model,export
from clay.verify import Rig
from depth.rays import digest
from depth.evaluate import all_pass
from depth import relative
import argparse


def run(bounded,unfiltered):
    body,v,t,obs,maps,target,pick = problem()
    limits = DEST/'free-precision.json'
    fixed = read(limits)
    assert fixed['source']==dict(goal=digest(target),start=digest(v),basis=digest(pick),
        maps={o.name:dict(camera=o.camera.record(),z=digest(o.z),valid=digest(o.valid)) for o in obs})
    bounds = fixed['precision']
    visible = obs[:-1]
    result = dict(precision=sha(limits),controls=len(pick),vertices=len(v),triangles=len(t),
                  start=score(v,t,obs,bounds),operator=sha(ROOT/'pipeline/depth/relative.py'))
    def controller(start):
        if not bounded:
            return solve(start,t,visible,maps,iterations=20,robust_cells=False)
        pitch = np.median([1./o.camera.scale for o in visible])
        precision = relative.Precision(2.*pitch,((4.*pitch,pitch),(pitch,pitch/2.)),robust_cells=not unfiltered)
        return relative.solve(start,t,visible,maps,precision)
    recovered,result['iterations'] = controller(v)
    result['maximumPositionErrorMm'] = np.linalg.norm(target-recovered,axis=1).max()
    result['unchanged'] = np.max(abs(controller(target)[0]-target))
    joints,parts = model(body)
    parts[0].v = recovered
    suffix = 'unfiltered' if unfiltered else 'bounded' if bounded else 'control'
    file = CACHE/f'relative-{suffix}.glb'
    export(file,joints,parts)
    back = Rig(file)
    out,faces = back.parts['Skin']
    assert np.array_equal(faces,parts[0].t)
    result['exported'] = score(out,t,obs,bounds)
    result['sha256'] = sha(file)
    save(FOLDER/((suffix if bounded else 'free')+'.json'),result)
    for k,r in result['exported'].items():
        row = r['depth']
        print(k,row['agreeing'],row['valid'],'max',row['worstObserved'],'tolerance',row['tolerance'])
    print('Discrepancy',result['maximumPositionErrorMm'])
    print('Correct input moved',result['unchanged'])
    assert not all_pass(result['start'],MAIN)
    assert result['unchanged']==0.
    print('All pixels on all main views',all_pass(result['exported'],MAIN))
    if bounded and not unfiltered:
        assert all_pass(result['exported'],[*MAIN,'held'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bounded',action='store_true')
    parser.add_argument('--unfiltered',action='store_true')
    args = parser.parse_args()
    run(args.bounded or args.unfiltered,args.unfiltered)
