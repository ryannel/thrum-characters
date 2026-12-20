"""Known surface with actual rim pressure, and a single erroneous silhouette."""
from unittest.mock import patch
from common import HERE,read,sha,np,save
from depth import silhouette,relative,retention,fusion
from depth.rays import face_geometry,digest
from depth.evaluate import all_pass
from control import MAIN,DEST,ellipsoid,camera,observe,main_views,roundtrip,precision,score
from chord_control import with_sensor
from hull_fit import SEAL,verify
from base import normals
from sculpt.finish import storage
from clay.score import band_spec
from clay.depth_fit import Recipe


def run():
    policy = verify()
    goal,faces = ellipsoid(500,[0.,0.,0.],[70.,110.,88.])
    axes = normals(goal,faces)
    # An inflated start, with a second low-frequency displacement on one
    # quadrant. The same 500 controls can represent the exact solution.
    start = goal+axes*(8.+3.*np.sin(goal[:,0]/35.)*np.cos(goal[:,1]/45.))[:,None]
    obs = main_views(goal,faces)
    withheld = observe('held',camera(37.,-13.),goal,faces)
    targets = [*obs,withheld]
    fixed = precision(goal,faces,targets)
    ref = DEST/'hull-precision.json'
    if not ref.exists():
        save(ref,fixed)
    assert read(ref)==fixed
    outlines = {o.name:silhouette.Outline(o.camera,o.valid) for o in obs}
    views = [with_sensor(o,goal,faces) for o in obs]
    span = read(HERE/'correlation.json')['span']
    limits = read(HERE/'tolerances.json')['limits']
    width = limits['depth']['toleranceSpan']*span
    pr = relative.Precision(width,tuple((r,t) for _,r,t in band_spec(limits,span)),
                            slopes=Recipe().slopes*span)
    maps = fusion.basis(axes)
    conf = {o.name:np.ones(len(goal)) for o in obs}
    energy,_ = retention.operator(start,faces,policy['lengthSpan']*span)
    prior = sum(k.T@energy@k for k in maps)
    increment = relative.increment

    def exterior(p,report,fields):
        _,area = face_geometry(p,faces)
        m = np.bincount(faces.ravel(),np.repeat(area/3.,3),minlength=len(p))
        return list(silhouette.rows(fields,p,maps,m,conf,width,width/1.96,report))

    # Crop just one reference inwards. It cannot provide two opposed votes.
    previous = outlines['left']
    narrow = previous.interior.copy()
    narrow[:,:narrow.shape[1]//2] = False
    wrong = dict(outlines,left=silhouette.Outline(previous.camera,narrow))
    assert np.any(wrong['left'].exterior(goal)[0]>width)
    assert not exterior(goal,{},wrong) and not exterior(goal,{},outlines)

    def update(p,t,views,maps,pr,*,report,**kw):
        def terms():
            yield from exterior(p,report,outlines)
            n,_ = face_geometry(p,t)
            planes = fusion.plane_rows(maps,t,n)
            for view in views:
                yield from retention.reserve(view,p,p,t,planes,n,pr)
        return increment(p,t,views,maps,pr,constraints=terms(),**kw)

    result = dict(maskTest='one false silhouette, zero rows',policy=sha(SEAL),precision=sha(ref),
        start=score(start,faces,targets,fixed),source=digest(goal),first={},steps=[])
    def step(p,t,views,maps,pr,**kw):
        state = {}
        x,log = update(p,t,views,maps,pr,report=state,**kw)
        result['steps'].append(state)
        return x,log

    # Measure both the bare linear system and the actual bounded solve.
    # A nonzero dot product of finite-precision tangents and normals can
    # survive round-trip even in a float GLB at a coordinate near zero.
    delta,_ = update(start,faces,views,maps,pr,prior=prior,report=result['first'])
    assert all(r['active']>0 for r in result['first'].values())
    fixed_step,_ = update(goal,faces,views,maps,pr,prior=prior,report={})
    raw = fusion.apply(maps,fixed_step)
    result['tangentRoundoffMm'] = float(abs(raw).max())
    result['storedRoundoffMm'] = float(abs(storage(goal+raw)-storage(goal)).max())
    print('Raw step on exact input',result['tangentRoundoffMm'],'mm. Stored motion',
          result['storedRoundoffMm'],'mm')
    result['rawOne'] = score(start+fusion.apply(maps,delta),faces,targets,fixed)
    def broad(p,t,views,maps,pr,**kw):
        return update(p,t,views,maps,pr,prior=prior,report={},**kw)
    with patch.object(relative,'increment',broad):
        intermediate,result['broadLog'] = relative.solve(start,faces,views,maps,pr,iterations=1)
        same,result['fixedLog'] = relative.solve(goal,faces,views,maps,pr,iterations=1)
    result['correctFirstMotion'] = float(abs(same-goal).max())
    assert result['correctFirstMotion']==0. and result['fixedLog'][0]['before']==0.
    assert result['broadLog'][0]['after']<result['broadLog'][0]['before']
    result['afterOne'] = score(intermediate,faces,targets,fixed)
    print('Initial active constraints',result['first'])
    print('First step, passing pixels',*[result['afterOne'][k]['depth']['agreeing'] for k in MAIN])
    with patch.object(relative,'increment',step):
        recovered,log = relative.solve(intermediate,faces,views,maps,pr,iterations=40)
        same,_ = relative.solve(goal,faces,views,maps,pr)
    out,history = retention.retain(storage(start),recovered,faces,lambda:views,
                                    max(r for r,_ in pr.bands),store=storage)
    (positions,indices),digest_glb = roundtrip('hull-control',out,faces)
    assert np.array_equal(indices,faces) and np.array_equal(positions,out)
    result.update(exported=score(positions,faces,targets,fixed),sha256=digest_glb,
                  coverage=history,iterations=log,unchanged=float(abs(same-goal).max()))
    save(DEST/'hull.json',result)
    for k,data in result['exported'].items():
        d = data['depth']
        print(k,d['agreeing'],d['valid'],'max',d['worstObserved'],'tolerance',d['tolerance'])
    print('Correct input motion',result['correctFirstMotion'],result['unchanged'])
    assert not all_pass(result['start'],MAIN) and not all_pass(result['afterOne'],MAIN)
    assert result['unchanged']==0. and all_pass(result['exported'],[*MAIN,'held'])


if __name__=='__main__':
    run()
