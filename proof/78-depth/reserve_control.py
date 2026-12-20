"""Separate a fixed soft prior from maintaining the previous valid rays.

Use one known target and precision file throughout. Test the fixed prior,
a moving trust region and the hard coverage condition in isolation. No
observations or evaluation thresholds change.
"""
from unittest.mock import patch
from common import HERE,CACHE,read,sha,np,save
from depth import retention,relative,chords
from depth.rays import digest
from depth.evaluate import all_pass
from control import MAIN,DEST,score
from free import problem
from chord_control import with_sensor
from reserve_fit import verify,SEAL
from clay.rig import model,export
from clay.verify import Rig
from sculpt.finish import storage
import sys


def run(method):
    verify()
    body,v,t,obs,maps,target,pick = problem()
    limits = DEST/'free-precision.json'
    fixed = read(limits)
    assert fixed['source']==dict(goal=digest(target),start=digest(v),basis=digest(pick),
        maps={o.name:dict(camera=o.camera.record(),z=digest(o.z),valid=digest(o.valid)) for o in obs})
    bounds = fixed['precision']
    visible = [with_sensor(o,target,t) for o in obs[:-1]]
    pitch = np.median([1./o.camera.scale for o in visible])
    pr = relative.Precision(2.*pitch,((4.*pitch,pitch),(pitch,pitch/2.)))
    assert method in ('fixed','moving','coverage')
    result = dict(precision=sha(limits),policy=sha(SEAL),controls=len(pick),method=method,
                  start=score(v,t,obs,bounds),normals={o.name:digest(o.normal) for o in visible})
    increment = relative.increment
    def step(p,t,views,maps,pr,**kw):
        report = {}
        if method=='coverage':
            extra = chords.constraints(p,t,views,maps,pr,stats=report)
        else:
            extra = retention.constraints(p,t,views,maps,pr,stats=report,original=v if method=='fixed' else p)
        out = increment(p,t,views,maps,pr,constraints=extra,**kw)
        print(method,'step',sum(r['active'] for r in report.values()),'active',flush=True)
        return out
    with patch.object(relative,'increment',step):
        proposal,log = relative.solve(v,t,visible,maps,pr,iterations=40)
        # A fresh, already-correct case has zero loss before any step.
        result['unchanged'] = np.max(abs(relative.solve(target,t,visible,maps,pr)[0]-target))
    s = storage(v)
    recovered,history = retention.retain(s,proposal,t,lambda:visible,4.*pitch,store=storage)
    result.update(iterations=log,coverage=history,maximumCorrectionMm=np.linalg.norm(
        recovered-storage(proposal),axis=1).max(),maximumPositionErrorMm=np.linalg.norm(recovered-target,axis=1).max())
    joints,parts = model(body)
    parts[0].v = recovered
    file = CACHE/('reserve-control-'+method+'.glb')
    export(file,joints,parts)
    out,faces = Rig(file).parts['Skin']
    assert np.array_equal(faces,parts[0].t) and np.array_equal(out,recovered)
    rays = score(out,t,obs,bounds)
    result.update(exported=rays,sha256=sha(file),passed=all_pass(rays,[*MAIN,'held']))
    save(DEST/('reserve-'+method+'.json'),result)
    for k,r in rays.items():
        row = r['depth']
        print(method,k,row['agreeing'],row['valid'],'max',row['worstObserved'],'tolerance',row['tolerance'])
    print(method,'Correct input moved',result['unchanged'],'restoration',result['maximumCorrectionMm'])
    assert not all_pass(result['start'],MAIN) and not any(history[-1]['lost'].values())
    assert result['unchanged']==0.
    if method=='coverage':
        assert result['passed']


if __name__=='__main__':
    for job in sys.argv[1:]:
        run(job)
