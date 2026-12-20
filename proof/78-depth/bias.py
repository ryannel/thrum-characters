"""Isolate the photograph cage prior on exactly the clean free-cage test.

No landmarks, estimated normals or image outlines are reintroduced. Run the
production range update with its real regularisation and strain limit. Then
keep its estimate on the declared degrees of freedom as the starting point
for the bounded solver. Never use target positions to solve either problem.
"""
from common import HERE,ROOT,CACHE,read,sha,save,np
from free import problem
from dataclasses import asdict
from control import score,DEST,MAIN
from depth.rays import digest
from depth import optimize
from depth.evaluate import all_pass
from clay import depth_fit,registration
from clay.rig import model,export
from clay.verify import Rig
from clay.fit import safety


def projected(cage,estimate,pick,axis):
    """Initialise permitted degrees of freedom using only estimated displacements."""
    a = axis[pick]
    x = np.sum((estimate[pick]-cage[pick])*a,axis=1)/np.sum(a*a,axis=1)
    start = cage.copy()
    start[pick] += x[:,None]*a
    return start


def run():
    desc = {}
    body,v,t,obs,maps,target,pick = problem(desc)
    bounds = read(DEST/'free-precision.json')
    assert bounds['source']==dict(goal=digest(target),start=digest(v),basis=digest(pick),
        maps={o.name:dict(camera=o.camera.record(),z=digest(o.z),valid=digest(o.valid)) for o in obs})
    limits = bounds['precision']
    visible = obs[:-1]
    recipe = depth_fit.Recipe()
    cage,q,full,stencil,locks,span = [desc[k] for k in ('cage','topology','skin','stencil','marks','span')]
    assert np.array_equal(stencil@cage,v)
    assert np.array_equal(registration.head_triangles(v,full,span),t)
    axis = depth_fit.direction(cage,q,locks,span)
    answer = dict(recipe=asdict(recipe),precision=sha(DEST/'free-precision.json'),
                  controller=sha(ROOT/'pipeline/depth/optimize.py'),stages={})

    def photo(initial):
        return depth_fit.refine(initial,q,stencil,full,locks,{},visible,span,recipe)

    def test(name,mesh):
        joints,parts = model(body)
        parts[0].v = mesh
        dest = CACHE/('bias-'+name+'.glb')
        export(dest,joints,parts)
        out,faces = Rig(dest).parts['Skin']
        assert np.array_equal(faces,full)
        rays = score(out,t,obs,limits)
        assertion = all_pass(rays,[*MAIN,'held'])
        support = safety(v,out,faces)
        answer['stages'][name] = dict(sha256=sha(dest),rays=rays,safety=support,
            maxBeforeStorageMm=float(np.linalg.norm(mesh-target,axis=1).max()),allRays=assertion)
        print(name,'peak mm',answer['stages'][name]['maxBeforeStorageMm'],'passed',assertion,support)
        for k,r in rays.items():
            d = r['depth']
            print(' ',k,d['agreeing'],'/',d['valid'],'median',d['median'],'p95',d['p95'],'worst',d['worstObserved'])
        return assertion

    fitted,answer['cageSteps'] = photo(cage)
    test('regularized',stencil@fitted)
    start = stencil@projected(cage,fitted,pick,axis)
    test('inBasis',start)
    restored,answer['boundedSteps'] = optimize.solve(start,t,visible,maps,iterations=20)
    test('continued',restored)
    # This independent fixed-point check runs after all estimates have been made.
    goal = desc.pop('goal')
    assert np.max(np.abs(stencil@goal-target))<1.e-10
    fixed,_ = photo(goal)
    answer['regularizedFixedMm'] = float(abs(fixed-goal).max())
    print('Correct input, regularized cage movement',answer['regularizedFixedMm'])
    save(DEST/'bias.json',answer)
    assert answer['stages']['continued']['allRays']


if __name__=='__main__':
    run()
