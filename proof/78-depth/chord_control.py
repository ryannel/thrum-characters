"""Directional inequalities on the original clean, subdivided head problem."""
from dataclasses import replace
from unittest.mock import patch
from common import HERE,ROOT,CACHE,read,sha,np,save
from depth import chords,relative
from depth.rays import face_geometry,digest
from depth.evaluate import all_pass
from control import MAIN,DEST,score
from free import problem
from clay.rig import model,export
from clay.verify import Rig
from chord_fit import verify,SEAL


def with_sensor(o,target,t):
    """First-hit facet normals on the same rays. No 3D correspondences go into fitting."""
    h,_,z = o.render(target,t)
    assert np.array_equal(o.z,z)
    field = np.zeros((*h.shape,3))
    n,_ = face_geometry(target,t)
    field[o.valid] = n[h[o.valid]]@o.camera.R.T
    return replace(o,normal=field)


def run():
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
    result = dict(precision=sha(limits),policy=sha(SEAL),controls=len(pick),start=score(v,t,obs,bounds),
                  normals={o.name:digest(o.normal) for o in visible},steps=[])
    # With a synthetic range sensor we have no earlier photographic fit
    # to retain. Use just the geometric inequalities on top of the control.
    original = relative.increment
    def increment(p,t,views,maps,pr,**kw):
        report = {}
        extra = chords.constraints(p,t,views,maps,pr,stats=report)
        out = original(p,t,views,maps,pr,constraints=extra,**kw)
        result['steps'].append(report)
        print('Step',len(result['steps']),sum(r['active'] for r in report.values()),
              sum(r['energy'] for r in report.values()),flush=True)
        return out
    assert not list(chords.constraints(target,t,visible,maps,pr))
    with patch.object(relative,'increment',increment):
        recovered,log = relative.solve(v,t,visible,maps,pr)
        result['unchanged'] = np.max(abs(relative.solve(target,t,visible,maps,pr)[0]-target))
    result['iterations'] = log
    result['maximumPositionErrorMm'] = np.linalg.norm(target-recovered,axis=1).max()
    joints,parts = model(body)
    parts[0].v = recovered
    file = CACHE/'chords-control.glb'
    export(file,joints,parts)
    out,faces = Rig(file).parts['Skin']
    assert np.array_equal(faces,parts[0].t)
    result['exported'] = score(out,t,obs,bounds)
    result['sha256'] = sha(file)
    save(DEST/'chords.json',result)
    for k,r in result['exported'].items():
        row = r['depth']
        print(k,row['agreeing'],row['valid'],'max',row['worstObserved'],'tolerance',row['tolerance'])
    print('Discrepancy',result['maximumPositionErrorMm'])
    print('Correct input moved',result['unchanged'])
    assert not all_pass(result['start'],MAIN)
    assert result['unchanged']==0.
    print('All pixels on all main views',all_pass(result['exported'],MAIN))
    assert all_pass(result['exported'],[*MAIN,'held'])


if __name__=='__main__':
    run()
