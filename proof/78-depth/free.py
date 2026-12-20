"""Larger blind control on the subdivided HM08 head.

A different control at every visible cage site. No bump bases, anatomical
feature labels or locations of the changes are supplied to fusion.solve.
The off-axis camera sees the resulting export only after the fit.
"""
from common import HERE, ROOT, CACHE, read, save, sha, np
from control import observe, camera, precision, score, MAIN, DEST
from base import triangles, normals, catmull, unit
from clay.rig import template, patches, model, export
from clay.registration import head_triangles
from clay.depth_fit import direction,anchors
from clay.verify import Rig
from depth import fusion
from depth.evaluate import all_pass
from depth.camera import Camera
from depth.rays import face_geometry,digest
from scipy import sparse
import argparse


def problem(construction=None):
    recipe = read(ROOT/'templates/recipe.json')
    body = template(recipe)
    ids,q,_ = patches(body)
    base = body[ids]
    S,first = catmull(len(ids),q)
    U,last = catmull(S.shape[0],first)
    B = (U@S).tocsr()
    v = B@base
    t = head_triangles(v,triangles(last),recipe['pupilSpanMm'])
    # Use the range fit's permitted anatomical directions and stencil.
    axes = direction(base,q,anchors(body)[ids],recipe['pupilSpanMm'])
    scale = 2.
    size = (533,554)
    cameras = {}
    for key,yaw,pitch in zip((*MAIN,'held'),(0,-90,180,90,-32),(0,0,0,0,29)):
        c = camera(yaw,pitch,scale,(267.57,230.45,0.))
        cameras[key] = Camera(c.R,c.scale,c.offset+(np.array([0,0,80])@c.R.T)*[scale,-scale,1.])
    # Determine the observable basis on the initial, unperturbed mesh only.
    counts = np.zeros(len(base))
    n,_ = face_geometry(v,t)
    for k in MAIN:
        o = observe(k,cameras[k],v,t,size)
        h,_,_ = o.render(v,t)
        hit = h[o.valid]
        support = np.bincount(hit,weights=(n[hit]@o.camera.R[2])**2,minlength=len(t))
        counts += B.T@np.bincount(t.ravel(),weights=support.repeat(3)/3,minlength=len(v))
    # One square mm of incidence-weighted data per degree of freedom.
    pick = np.where((counts>=scale**2)&(np.linalg.norm(axes,axis=1)>0))[0]
    maps = fusion.basis(axes[pick],B[:,pick])
    x,y,z = base[pick].T
    # Analytic displacement is used only to manufacture the observations.
    amp = 1.32*np.sin((x+y)/24.)*np.cos(z/17.)+.36*np.cos((y-z)/6.+.8)
    target = v+fusion.apply(maps,amp)
    if construction is not None:
        # Test fixture only. Give a separate fixed-point check its start
        # in control coordinates as well as export coordinates.
        true_cage = base.copy()
        true_cage[pick] += axes[pick]*amp[:,None]
        construction.update(cage=base,goal=true_cage,topology=q,skin=triangles(last),stencil=B,
                            marks=anchors(body)[ids],span=recipe['pupilSpanMm'])
    obs = [observe(k,c,target,t,size) for k,c in cameras.items()]
    return body,v,t,obs,maps,target,pick


def run(bounded):
    body,v,t,obs,maps,target,pick = problem()
    limits = DEST/'free-precision.json'
    print('Unknowns',len(pick),'max mm',np.linalg.norm(v-target,axis=1).max(),flush=True)
    tag = dict(goal=digest(target),start=digest(v),basis=digest(pick),
               maps={o.name:dict(camera=o.camera.record(),z=digest(o.z),valid=digest(o.valid)) for o in obs})
    if limits.exists():
        info = read(limits)
        if tag!=info['source']:
            raise ValueError('Different clean control')
        bounds = info['precision']
    else:
        bounds = precision(target,t,obs)
        save(limits,dict(source=tag,precision=bounds))
    print('Bounds',[(k,v['tolerance']) for k,v in bounds.items()],flush=True)
    visible = obs[:-1]
    result = dict(precision=sha(limits),controls=len(pick),vertices=len(v),triangles=len(t),
                  start=score(v,t,obs,bounds))
    if bounded:
        from depth.optimize import solve
        result['controller'] = sha(ROOT/'pipeline/depth/optimize.py')
    else:
        solve = fusion.solve
    recovered,result['iterations'] = solve(v,t,visible,maps,iterations=20)
    result['maximumPositionErrorMm'] = np.linalg.norm(target-recovered,axis=1).max()
    result['unchanged'] = np.max(abs(solve(target,t,visible,maps,iterations=1)[0]-target))
    joints,parts = model(body)
    parts[0].v = recovered
    file = CACHE/('bounded-control.glb' if bounded else 'free-control.glb')
    export(file,joints,parts)
    back = Rig(file)
    out,faces = back.parts['Skin']
    assert np.array_equal(faces,parts[0].t)
    result['exported'] = score(out,t,obs,bounds)
    result['sha256'] = sha(file)
    save(DEST/('bounded.json' if bounded else 'free.json'),result)
    for k,r in result['exported'].items():
        row = r['depth']
        print(k,row['agreeing'],row['valid'],'max',row['worstObserved'],'tolerance',row['tolerance'])
    print('Discrepancy',result['maximumPositionErrorMm'])
    print('Correct input moved',result['unchanged'])
    assert not all_pass(result['start'],MAIN)
    assert result['unchanged']==0.
    print('All pixels on all main views',all_pass(result['exported'],MAIN))
    if bounded:
        assert all_pass(result['exported'],[*MAIN,'held'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bounded',action='store_true')
    run(parser.parse_args().bounded)
