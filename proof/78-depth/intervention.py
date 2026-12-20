"""Inject known relief in decoded range only, with every original file kept intact."""
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch
import sys
import cv2
from common import HERE, ROOT, CACHE, saved, read, save, sha, np
from clay import registration, observations, camera_fit, fit, depth_fit
from clay.rig import Surface
from clay.score import Fixture
from depth.rays import digest
from raster import raster, sample

# Two signed perturbations, distant from the feature that motivated this study.
# Camera coordinates and model scale are fixed before opening any candidate.
FEATURES = dict(raised=(-.38,.68,.10,.05), recessed=(.38,.68,.045,-.035))


def intervention(folder,cal):
    body,_,_,panels,report = registration.load(folder,cal)
    s = Surface(body)
    span = report['span']
    v = s.smooth(body)
    t = registration.head_triangles(v,s.tri,span)
    target = v.copy()
    for x,y,r,height in FEATURES.values():
        squared = ((v[:,0]/span-x)**2+(v[:,1]/span-y)**2)/r**2
        height = np.where((v[:,2]>-.75*span)&(squared<16.),height*np.exp(-.5*squared),0.)
        target[:,2] += span*height
    values = {}
    diagnostics = {}
    for key,o in panels.items():
        view = registration.metric_view(key,o,report['views'][key])
        a,_,z = view.render(v,t)
        b,_,w = view.render(target,t)
        # Compare on common rays of the known construction. Cut away
        # silhouette events where no corresponding depth exists.
        ok = view.valid&(a>=0)&(b>=0)
        delta = np.where(ok,w-z,0.)
        if np.max(abs(delta))>span:
            raise ValueError('Discontinuous perturbation')
        values[key] = delta/report['views'][key]['calibration']['scale']
        diagnostics[key] = dict(digest=digest(delta),affected=int(np.sum(abs(delta)>.001)),
                                peakPositive=float(np.max(delta)),peakNegative=float(np.min(delta)))
    return values,diagnostics,panels,report


def response(before,after,view,span,change,fixture):
    a,b = [fixture.geometry(f)[0] for f in (before,after)]
    i,_,initial = view.render(*a)
    j,_,moved = view.render(*b)
    valid = view.valid&(i>=0)&(j>=0)
    y,x = np.indices(view.z.shape)
    p = view.camera.unproject(np.stack((x,y,initial),2))
    field = moved-initial
    result = {}
    edited = np.zeros_like(valid)
    for k,(u,v,r,_) in FEATURES.items():
        radial = np.hypot(p[:,:,0]/span-u,p[:,:,1]/span-v)/r
        interior = valid&(radial<=2.)
        core = valid&(radial<=.5)
        halo = valid&(radial>=3)&(radial<=4)
        edited |= radial<4
        if not core.any():
            raise ValueError('Intervention lost coverage')
        a,b = change[interior],field[interior]
        result[k] = dict(sigmaMm=r*span,count=int(interior.sum()),sourceCoreMm=float(np.mean(change[core])),
            outputCoreMm=float(np.mean(field[core])),coefficient=float(a@b/(a@a)),
            residualRms=float(np.mean((b-a)**2)**.5),haloP95Mm=float(np.percentile(abs(field[halo]),95)))
    result.update(remoteP95Mm=float(np.percentile(abs(field[valid&~edited]),95)),
                 changedVisibility=int(np.sum(((i>=0)!=(j>=0))&view.valid)))
    return result


def execute(name,method):
    folder,_,_ = saved(name)
    root = CACHE/name
    cal = root/'registered'
    before = root/method/'clay.glb'
    after = root/'control'/method/'clay.glb'
    after.parent.mkdir(exist_ok=True,parents=True)
    values,diag,panels,reg = intervention(folder,cal)
    fixture = Fixture.load(cal,reg)
    record = dict(calibration=sha(cal/'cameras.json'),base=sha(before),maps=diag,
                  placement=FEATURES,changed='decoded depth only',method=method)
    # The test substitutes arrays AFTER each source validation. The inputs
    # on disk and all ordinary loaders remain unchanged. The previous solver
    # still performs its usual internal pose and range re-estimation.
    original_all = observations.all_views
    original_close = camera_fit.original

    def change(view,key):
        if view.depth is not None:
            view.depth = view.depth+values[key]
        return view

    def sheet(*args,**kwargs):
        o,p,m = original_all(*args,**kwargs)
        for k,r in o.items():
            change(r,'atlasFront' if k=='front' else k)
        return o,p,m

    def portrait(*args,**kwargs):
        return change(original_close(*args,**kwargs),'front')

    if method in ('legacy','disabled'):
        with patch.object(observations,'all_views',side_effect=sheet),patch.object(camera_fit,'original',side_effect=portrait):
            result = fit.solve(folder,after,bundle_fit=True,final=True,photo_angles=True,
                               ablate_depth=method=='disabled',save_cage=True)
            result['intervention'] = record
            save(after.with_name('report.json'),result)
    else:
        prior = read(before.with_name('report.json'))
        recipe = prior['recipe']
        count = len(prior['views'])-1
        function = registration.load
        def altered(*args,**kwargs):
            v,p,pts,o,r = function(*args,**kwargs)
            for k,obs in o.items():
                change(obs,k)
            return v,p,pts,o,r
        with ExitStack() as stack:
            stack.enter_context(patch.object(registration,'load',side_effect=altered))
            native = None
            if 'native' in prior:
                from turnaround import fields
                native = root/'native/saved'
                if sha(native/'registration.json')!=prior['native']:
                    raise ValueError('Different native pixels for intervention')
                factory = fields.measurement
                def changed_native(dest,key,*args,**kwargs):
                    view = factory(dest,key,*args,**kwargs)
                    step = values[key]*reg['views'][key]['calibration']['scale']
                    # Interpolate just the intervention (not a reference).
                    delta = cv2.warpAffine(step,np.float32([[.25,0,-.375],[0,.25,-.375]]),view.z.shape[::-1],
                                           flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
                    return replace(view,z=view.z+delta)
                stack.enter_context(patch.object(fields,'measurement',side_effect=changed_native))
            result = depth_fit.fit(folder,cal,after,count=count,recipe=depth_fit.Recipe(**recipe),native=native)
            result['intervention'] = dict(record)
            save(after.with_name('report.json'),result)
    record['edited'] = sha(after)
    for k in ('front','atlasFront'):
        r = reg['views'][k]
        view = registration.metric_view(k,panels[k],r)
        record[k] = response(before,after,view,reg['span'],values[k]*r['calibration']['scale'],fixture)
    if method in ('disabled','off') and record['base']!=record['edited']:
        raise AssertionError('Depth depended on a disabled observation')
    out = HERE/name/'intervention' if method in ('legacy','disabled','four','ten','off') else CACHE/name/'control'
    save(out/(method+'.json'),record)
    print(name,method,record['front'],flush=True)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        execute(*arg.split('/'))
