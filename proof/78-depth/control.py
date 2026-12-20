"""Known surfaces. The fitter sees a different start and maps, never target vertices."""
from dataclasses import replace
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from common import HERE, CACHE, save, np, sha
from base import normals
from raster import raster
from depth.rays import View, interior, coverage
from depth.camera import Camera, affine, register
from depth.fusion import solve, basis, Settings
from depth.evaluate import evaluate, all_pass
from clay.rig import Part, export
from clay.verify import Rig

MAIN = ('front', 'left', 'rear', 'right')
DEST = HERE/'control'


def ellipsoid(count, center, radii, seed=0., roll=0.):
    y = (np.arange(count)+.5)*2/count-1
    a = np.arange(count)*np.pi*(np.sqrt(5)-1)+seed
    r = np.sqrt(1-y*y)
    p = np.column_stack([r*np.cos(a), y, r*np.sin(a)])
    t = ConvexHull(p).simplices.copy()
    u, v, w = p[t].transpose(1, 0, 2)
    flip = np.einsum('ij,ij->i', np.cross(v-u, w-u), u) < 0
    t[flip] = t[flip, ::-1]
    return Rotation.from_euler('z', roll, degrees=True).apply(p*radii)+center, t


def camera(yaw, pitch=0., scale=1.37, offset=(157., 161., 0.)):
    return Camera(Rotation.from_euler('YX', [yaw, pitch], degrees=True).as_matrix(), scale, offset)


def observe(name, cam, v, t, size=(320,330)):
    h, _, d = raster(cam.project(v), t, *size)
    return View(name, cam, d, interior(h>=0))


def main_views(v, t, **kwargs):
    return [observe(key, camera(yaw, **kwargs), v, t)
            for key, yaw in zip(MAIN, (0, -90, 180, 90))]


def double_render(projected, t, shape):
    """Independent double-precision triangle scan, integer pixel centres."""
    z = np.full(shape, -np.inf)
    for a,b,c in projected[t]:
        x0,y0 = np.maximum(0, np.ceil(np.minimum(np.minimum(a,b),c)[:2])).astype(int)
        x1,y1 = np.minimum(shape[::-1], np.floor(np.maximum(np.maximum(a,b),c)[:2])+1).astype(int)
        if x1<=x0 or y1<=y0:
            continue
        B = np.array([b-a, c-a])
        if abs(np.linalg.det(B[:,:2])) < 1.e-14:
            continue
        grid = np.indices((y1-y0,x1-x0))[::-1].reshape(2,-1).T
        uv = (grid+[x0,y0]-a[:2])@np.linalg.inv(B[:,:2])
        inside = (uv.min(1)>=0)&(uv.sum(1)<=1)
        p = z[y0:y1,x0:x1]
        q = np.where(inside,a[2]+uv@B[:,2],-np.inf).reshape(p.shape)
        np.maximum(p,q,out=p)
    return z


def precision(v,t,views,*,metres_per_unit=.001):
    """Measure coordinate quantisation, raster arithmetic and export BEFORE fit."""
    stats = {}
    for o in views:
        exact = double_render(o.camera.project(v),t,o.z.shape)
        ix = o.valid
        if not np.isfinite(exact[ix]).all():
            raise AssertionError('Disagreement on interior coverage')
        values = {'direct':float(abs(exact[ix]-o.z[ix]).max())}
        # Envelope the float32 metre store with its adjacent representable
        # values. These rays and the one-pixel erosion stay fixed thereafter.
        storage = (v*metres_per_unit).astype('f')
        for k,pos in [('nearest',storage),('lower',np.nextafter(storage,np.float32(-np.inf))),
                      ('upper',np.nextafter(storage,np.float32(np.inf)))]:
            hit,_,d = o.render(pos.astype(float)*(1./metres_per_unit),t)
            assert np.all(hit[ix]>=0)
            values[k] = float(abs(exact[ix]-d[ix]).max())
        stats[o.name] = dict(tolerance=max(values.values())+values['direct'], precision=values,
                             interior=int(ix.sum()), foreground=int(np.isfinite(exact).sum()))
    return stats


def roundtrip(name, v, t):
    CACHE.mkdir(parents=True,exist_ok=True)
    file = CACHE/(name+'.glb')
    joints = {'Neck':(np.zeros(3), np.ones(3), None), 'Head':(np.zeros(3), np.ones(3), 'Neck')}
    for key in ('Left','Right'):
        joints[key] = (np.array([1.,0.,0.]), np.ones(3), 'Head')
    weights = np.zeros((len(v),4))
    weights[:,1] = 1.
    export(file,joints,[Part('Skin',v,t,weights)])
    return Rig(file).parts['Skin'], sha(file)


def score(p,t,views,limits):
    result = {}
    for o in views:
        hit,_,z = o.render(p,t)
        result[o.name] = evaluate(o,hit,z,limits[o.name]['tolerance'])[0]
    return result


def head(*,solver=solve,dest=DEST,prefix=''):
    v,t = ellipsoid(500,[0,0,0],[70.,110.,88.])
    axis = normals(v,t)
    x,y,z = v.T
    feature = np.exp(-((x-14)**2+(y+5)**2)/150)*(z>0)
    broad = 4*np.sin(x/35+z/61)*np.cos(y/45)
    goal = v+axis*(broad+3.5*feature)[:,None]
    views = main_views(goal,t)
    held = observe('held',camera(37.,-13.),goal,t)
    limits = precision(goal,t,[*views,held])
    save(dest/'precision.json',limits)
    maps = basis(axis)
    result = {'unknowns':len(v),'triangles':len(t),'start':score(v,t,views,limits)}
    assert not all_pass(result['start'], MAIN)
    p, log = solver(v,t,views,maps,iterations=10)
    (out,tri), digest = roundtrip(prefix+'ellipsoid',p,t)
    result.update(glb=digest,iterations=log,exported=score(out,tri,[*views,held],limits))
    fixed, _ = solver(goal,t,views,maps,iterations=2)
    result['correctInputMaxMotion'] = float(abs(fixed-goal).max())
    # Only depths change. Solve the independent map set from the same start.
    alt = goal-axis*(3.5*feature)[:,None]
    base, _ = solver(v,t,main_views(alt,t),maps,iterations=10)
    observed = np.sum(axis*(out-base),axis=1)
    result['relief'] = dict(injectedPeak=float(3.5*feature.max()), recoveredPeak=float(observed.max()),
                            coefficient=float(feature@observed/(feature@feature)),
                            maxError=float(abs(observed-3.5*feature).max()))
    # Deliberately wrong extrinsics, then resection on 3D/2D fiducials.
    # This tests the projection and depth gauge separately from correspondence.
    markers = np.random.default_rng(42).uniform(-60,60,(27,3))
    wrong, resc, raw, corrected = [], [], [], []
    calibration = {}
    for o,yaw in zip(views,(13,-73,154,99)):
        bad = camera(yaw,7,1.21,(165.,143.,0.))
        xy = o.camera.project(markers)[:,:2]
        fitted = register(markers[:17],xy[:17])
        wrong.append(replace(o,camera=bad))
        resc.append(replace(o,camera=fitted))
        invalid = (o.z.astype(float)+22)/1.31
        raw.append(replace(o,z=invalid))
        refs = o.camera.project(markers)[:,2]
        record = affine((refs+22)/1.31,refs)
        corrected.append(replace(o,z=invalid*record['scale']+record['bias']))
        calibration[o.name] = dict(range=record, camera=fitted.record(), label=bad.record(),
            heldPx=float(np.linalg.norm(fitted.project(markers[17:])[:,:2]-xy[17:],axis=1).max()))
    result.update(calibration=calibration,wrongPose=score(goal,t,wrong,limits),wrongScale=score(goal,t,raw,limits))
    for key,group in [('resection',resc),('restoredRange',corrected)]:
        fit,_ = solver(v,t,group,maps,iterations=10)
        result[key] = score(fit,t,views,limits)
    # Contradict a *single* view on a compact patch without changing the mean appreciably.
    a = views[0]
    changed = a.z.copy()
    changed[154:163,166:177] += 3.
    conflict = replace(a,name='conflict',z=changed)
    pair = [*views,conflict]
    fit,_ = solver(v,t,pair,maps,settings=Settings(width=1.),iterations=10)
    result['conflict'] = score(fit,t,pair,dict(limits,conflict=limits['front']))
    result['singleBadView'] = score(goal,t,pair,dict(limits,conflict=limits['front']))
    save(dest/'head.json',result)
    for key in ('exported','resection','restoredRange','wrongPose','wrongScale','conflict'):
        print(key,{k:[v['depth']['agreeing'],v['depth']['valid']] for k,v in result[key].items()})
    print('relief',result['relief'])
    assert all_pass(result['exported'],[*MAIN,'held'])
    assert all(all_pass(result[k],MAIN) for k in ('resection','restoredRange'))
    assert all(not all_pass(result[k],MAIN) for k in ('wrongPose','wrongScale'))
    assert not all_pass(result['conflict'],[*MAIN,'conflict'])
    assert result['correctInputMaxMotion']==0 and abs(result['relief']['coefficient']-3.5)<.001


if __name__=='__main__':
    head()
