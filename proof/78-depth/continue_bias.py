"""Only change the coefficient of the incremental stiffness in the same control."""
from common import np,HERE,ROOT,CACHE,read,sha,save
from depth import continuation as solver
from depth.rays import digest
from depth.evaluate import all_pass
from clay import continuation as adapter
from clay.rig import model,export
from clay.fit import safety
from clay.verify import Rig
from control import MAIN,DEST,score
from free import problem
from continue_control import FOLDER,LIMITS,manifest
from unittest.mock import patch


def run():
    base=read(FOLDER/'hm.json')
    assert base['design']==manifest()
    setup={}
    body,v,t,obs,_,target,pick=problem(setup)
    skin=setup['skin']
    assert base['solve']['basis']==digest(pick)
    limits=read(DEST/'free-precision.json')['precision']
    before=score(v,t,obs,limits)
    assert before==base['start']
    truth=solver._variables
    data=dict(reference=sha(FOLDER/'hm.json'),program=sha(HERE/'continue_bias.py'),trials={})
    for label,constant in [('fixed',1.),('absent',0.)]:
        def proposal(vertices,triangles,views,basis,channels,protected,strength,damping,prior,occluder,direction):
            return truth(vertices,triangles,views,basis,channels,protected,constant,damping,prior,occluder,direction)
        with patch.object(solver,'_variables',proposal):
            estimate,detail=adapter.fit(body,v,skin,t,obs[:-1],setup['span'],LIMITS)
            fixed,_=adapter.fit(body,target,skin,t,obs[:-1],setup['span'],LIMITS)
        assert np.array_equal(fixed,target)
        assert detail['basis']==base['solve']['basis'] and detail['initial']==base['solve']['initial']
        joints,parts=model(body)
        parts[0].v=estimate
        path=CACHE/('continuation-'+label+'.glb')
        export(path,joints,parts)
        vertices,faces=Rig(path).parts['Skin']
        assert np.array_equal(faces,skin)
        results=score(vertices,t,obs,limits)
        ok=all_pass(results,[*MAIN,'held'])
        support=safety(v,vertices,faces)
        assert support['ok']
        data['trials'][label]=dict(coefficient=constant,steps=detail,glb=sha(path),exported=results,
                                  fixed=float(abs(fixed-target).max()),allCameras=ok,safety=support)
        print(label,len(detail['steps']),'steps','all cameras',ok,'SHA',sha(path))
        for key,row in results.items():
            d=row['depth']
            print(' ',key,'hits',d['agreeing'],'of',d['valid'],'p95',d['p95'],'max',d['worstObserved'])
        save(FOLDER/'weights.json',data)


if __name__=='__main__':
    run()
