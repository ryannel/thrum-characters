"""Paired, signed range intervention on the measurement strip, test-only."""
import argparse
from dataclasses import replace
from time import monotonic
from unittest.mock import patch
from common import HERE,CACHE,read,sha,np,save
from clay import registration,depth_fit,observations,camera_fit,fit
from clay.verify import Rig
from depth.rays import digest
from compare import check_export
from experiment import FREEZE,verify
from trace import HEIGHTS,BOUNDS,X,Y,GRID,sections
from failure import depths
from raster import sample
from render import Source
from turnaround import fields

PROTOCOL = HERE/'stage-protocol.md'
FRONTS = ('front','atlasFront')
METHODS = ('ten','four','off','legacy','disabled')
SIGNS = {'minus':-1,'plus':1}
DOWN = HEIGHTS[2]
RADIUS = BOUNDS[2]
ROWS = np.s_[5*DOWN+45:5*DOWN+55,abs(X)<RADIUS]


def delta(x,y,span):
    limits = read(HERE/'tolerances.json')['limits']
    sigma2 = np.prod([span*limits[k]['sigmaSpan'] for k in ('local','fine')])
    height = limits['depth']['toleranceSpan']*span
    def gaussian(centre):
        d = ((x-centre)**2+(y+DOWN)**2)/sigma2
        return height*np.where(d<16.,np.exp(-.5*d),0.)
    return gaussian(-.5*RADIUS)+gaussian(.5*RADIUS)


def pulse(v,span):
    assert np.array_equal(v.camera.R,np.eye(3))
    h,w = v.valid.shape
    x,y = np.ogrid[:w,:h]
    u = (x.ravel()-v.camera.offset[0])/v.camera.scale
    b = ((v.camera.offset[1]-y.ravel())/v.camera.scale)[:,None]
    return np.where(v.valid,delta(u,b,span),0).astype('f')


def strip(z):
    row = z[ROWS]
    assert np.isfinite(row).all() and np.all(row>-1000)
    return dict(section=sections(z)[2],depth=row.mean(axis=0).astype(float))


def compress(row):
    return dict(section=row['section'],depth=np.round(row['depth'],6))


def response(negative,baseline,positive,desired):
    before,mid,after = (x['depth'] for x in (negative,baseline,positive))
    odd = .5*(after-before)
    even = .5*(after+before)-mid
    score = float(odd@desired/(desired@desired))
    return dict(negative=compress(negative),baseline=compress(baseline),positive=compress(positive),
        gain=score,nonlinearRms=float(np.mean(even**2)**.5),evenMax=float(abs(even).max()),
        residualRms=float(np.mean((odd-desired)**2)**.5),
        differenceMm=positive['section']['width']-negative['section']['width'])


def file(s,m,label):
    return CACHE/s.name/'section-response'/m/label/'clay.glb'


def intent(s):
    _,_,_,panels,reg = registration.load(s.path,s.cal)
    span = reg['span']
    shape = delta(GRID[:,:,0],GRID[:,:,1],span)[ROWS].mean(0)
    report = dict(baseline=sha(FREEZE),protocol=sha(PROTOCOL),program=sha(HERE/'strip_response.py'),
        evidence=sha(s.native/'registration.json'),calibration=sha(s.cal/'cameras.json'),
        x=X[abs(X)<RADIUS].round(1),y=Y[ROWS[0]],intendedMm=shape,inputs={})
    values,native = {},{}
    for k in FRONTS:
        rec = reg['views'][k]
        view = registration.metric_view(k,panels[k],rec)
        grid = fields.measurement(s.native,k,s.raw)
        assert grid.camera.record()==view.camera.resample(4.).record()
        packed = pulse(view,span)
        values[k] = packed/rec['calibration']['scale']
        native[k] = pulse(grid,span)
        record = report['inputs'][k] = {}
        for role,original,step in [('packed',view,packed),('native',grid,native[k])]:
            xy = original.camera.project(GRID)[:,:,:2]
            assert np.all(sample(original.valid.astype('f'),xy)[ROWS]>.999)
            response_data = [strip(sample(original.z+i*step,xy)) for i in (-1,0,1)]
            record[role] = dict(digest=digest(step),changed=int((step!=0.).sum()),
                                **response(*response_data,shape))
            print(s.name,k,role,'directional change',round(record[role]['differenceMm'],2),
                  'gain',round(record[role]['gain'],6),flush=True)
    return values,native,report


def replay(s,m,label,packed,native):
    t0 = monotonic()
    out = file(s,m,label)
    out.parent.mkdir(parents=True,exist_ok=True)
    sign = SIGNS[label]
    captured = {}
    def trace(phase,v,t,*unused):
        captured[phase] = strip(depths(v,t))
    def edit(obs,k):
        assert obs.depth.shape==packed[k].shape
        obs.depth = obs.depth+sign*packed[k]
        return obs
    if m in ('legacy','disabled'):
        load = observations.all_views
        front = camera_fit.original
        def sheet(*a,**kw):
            panels,pts,meta = load(*a,**kw)
            edit(panels['front'],'atlasFront')
            return panels,pts,meta
        def close(*a,**kw):
            return edit(front(*a,**kw),'front')
        with patch.object(observations,'all_views',sheet),patch.object(camera_fit,'original',close):
            info = fit.solve(s.path,out,bundle_fit=True,final=True,photo_angles=True,
                             ablate_depth=m=='disabled',save_cage=True,trace=trace)
        save(out.with_name('report.json'),info)
    else:
        load = registration.load
        measurement = fields.measurement
        def inputs(*a,**kw):
            v,p,pts,panels,reg = load(*a,**kw)
            assert reg==s.reg
            for k in FRONTS:
                edit(panels[k],k)
            return v,p,pts,panels,reg
        def arrays(folder,k,*a,**kw):
            assert folder==s.native
            view = measurement(folder,k,*a,**kw)
            if k in FRONTS:
                return replace(view,z=view.z+sign*native[k])
            return view
        with patch.object(registration,'load',inputs),patch.object(fields,'measurement',arrays):
            info = depth_fit.fit(s.path,s.cal,out,count=4 if m=='four' else 10,
                    recipe=depth_fit.Recipe(use_depth=m!='off'),trace=trace,native=s.native)
        assert info['calibration']==sha(s.cal/'cameras.json') and info['native']==sha(s.native/'registration.json')
    assert sha(out)==info['sha256']
    if m in ('off','disabled'):
        assert sha(out)==sha(check_export(s.name,m))
    trace('GLB',*Rig(out).parts['Skin'])
    print(s.name,m,label,'width',round(captured['GLB']['section']['width'],2),
          'sha256',sha(out),'seconds',round(monotonic()-t0,1),flush=True)
    return dict(sha256=sha(out),poses=info['rig']['poses'],trace=captured)


def run(name,methods):
    s = Source(name,'saved')
    packed,native,doc = intent(s)
    root = HERE/name/'section-response'
    save(root/'inputs.json',doc)
    for m in methods:
        assert m in METHODS
        before = check_export(name,m)
        normal = strip(depths(*Rig(before).parts['Skin']))
        result = dict(inputs=sha(root/'inputs.json'),method=m,base=sha(before),published=False)
        for label in SIGNS:
            result[label] = replay(s,m,label,packed,native)
        a,b = [result[label]['trace'] for label in SIGNS]
        assert list(a)==list(b)
        result['effect'] = response(a['GLB'],normal,b['GLB'],doc['intendedMm'])
        for key in a:
            for label in SIGNS:
                trace = result[label]['trace']
                trace[key] = compress(trace[key])
        if m in ('off','disabled'):
            assert result['effect']['gain']==0.
        assert sha(s.native/'registration.json')==doc['evidence']
        save(root/(m+'.json'),result)
        print(name,m,'gain',result['effect']['gain'],'width response',result['effect']['differenceMm'],flush=True)


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--methods',default=','.join(METHODS))
    args.add_argument('--plan',action='store_true')
    args.add_argument('people',nargs='+')
    opts = args.parse_args()
    verify()
    for name in opts.people:
        run(name,[] if opts.plan else opts.methods.split(','))
