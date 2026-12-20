"""Remove one source of information at the first update, then replay unchanged."""
from dataclasses import replace
from unittest.mock import patch
from time import monotonic
import argparse
import json
from common import HERE,CACHE,read,sha,np,save
from clay import registration,depth_fit,score
from clay.rig import Surface
from clay.verify import Rig
from depth.rays import digest
from experiment import verify,FREEZE
from report import order,score_file
from render import Source
from trace import surface,profile
from turnaround.fields import measurement

# Initial frontal ranges, frontal tangents, use of ranges after that step.
SWITCHES = {'bypass':(False,False,True),'normals':(False,True,True),
            'ranges':(True,False,True),'early':(True,True,False)}


def output(s,m):
    return CACHE/s.name/'stage'/s.target/m/'clay.glb'


def manifest(s,m):
    return HERE/s.name/'stage'/(s.target+'-'+m+'.json')


def fit(s,label):
    t0 = monotonic()
    metric,slopes,late = SWITCHES[label]
    earlier = replace(depth_fit.Recipe(),use_depth=metric)
    later = replace(depth_fit.Recipe(),use_depth=late)
    original = depth_fit.register_landmarks
    raw,_,_,panels,reg = registration.load(s.path,s.cal)
    scaffold = Surface(raw)
    span = reg['span']
    sections = {}
    front = depth_fit.observations(raw,panels,reg,10,earlier,native=s.native)
    views = [replace(v,normal=v.normal if slopes else None) for v in front]
    control = {}
    def trace(phase,v,t):
        sections[phase] = surface(v,t)
        print(s.name,s.target,label,phase,profile(sections[phase]),flush=True)
    trace('camera scaffold',scaffold.smooth(raw),scaffold.tri)

    def start(body,obs,size,policy):
        assert np.array_equal(body,raw) and size==span and policy==later
        assert all(r.name==v.name and np.array_equal(r.valid,v.valid)
                   and r.camera.record()==v.camera.record() for r,v in zip(obs,views,strict=True))
        if not (metric or slopes):
            changed,log = body,[]
        else:
            changed,log = original(body,views,size,earlier)
        control['body'] = digest(changed)
        control['maxXYMm'] = float(abs(changed[:,:2]-body[:,:2]).max())
        assert control['maxXYMm']==0
        return changed,log

    out = output(s,label)
    with patch.object(depth_fit,'register_landmarks',start):
        fit = depth_fit.fit(s.path,s.cal,out,count=10,recipe=later,trace=trace,native=s.native)
    with np.load(out.with_name('cage.npz'),allow_pickle=False) as rec:
        body = rec['body']
        surf = Surface(body)
        trace('saved cage',surf.smooth(body),surf.tri)
    trace('GLB',*Rig(out).parts['Skin'])
    assert fit['sha256']==sha(out) and fit['native']==sha(s.native/'registration.json')
    assert fit['calibration']==sha(s.cal/'cameras.json') and not fit['published']
    ref = read(HERE/s.name/'fits'/('ten.json' if s.close else 'direct.json'))
    assert ref['fit']['inputs']==fit['inputs']
    if s.close and (metric,slopes) in ((False,True),(True,True)):
        saved = 'ten' if metric else 'off'
        known = read(HERE/s.name/'fits'/(saved+'.json'))
        assert sections['landmark ranges']==known['sections']['landmark ranges']
    save(manifest(s,label),dict(name=s.name,target=s.target,method=label,program=sha(HERE/'stage.py'),
         baseline=sha(FREEZE),earlyRange=metric,earlyNormals=slopes,lateRange=late,initial=control,
         calibration=fit['calibration'],native=fit['native'],glb=sha(out),cage=fit['cageHash'],
         rig=fit['rig'],published=False,sections=sections))
    print('Fit',out.relative_to(CACHE),sha(out),round(monotonic()-t0,1),'seconds',flush=True)


def check(s,methods):
    limits = read(HERE/'tolerances.json')['limits']
    bases = {m:read(manifest(s,m)) for m in methods}
    geometry = {}
    for m,doc in bases.items():
        assert doc['baseline']==sha(FREEZE) and doc['program']==sha(HERE/'stage.py')
        assert doc['native']==sha(s.native/'registration.json')
        assert doc['calibration']==sha(s.cal/'cameras.json')
        assert doc['glb']==sha(output(s,m))
        geometry[m] = s.fixture.geometry(output(s,m))
        doc.update(limits=limits,views={})
    ref = read(score_file(s.name,s.target,'ten' if s.close else 'direct'))
    for k in order(s.target):
        obs = measurement(s.native,k,s.raw,normals=True)
        domain = s.domain(k)[0]
        windows = score.windows(obs,s.fixture,domain)
        for m,doc in bases.items():
            r,fields,h,z = score.measure(obs,geometry[m],domain,windows,limits,s.fixture.span)
            r['renderedDigest'] = digest(np.where(h>=0,z,np.nan))
            for b in fields:
                assert all(r[b][spec]==ref['views'][k][b][spec] for spec in ('tolerance','valid'))
            for area,row in r['regions'].items():
                assert row.get('mask')==ref['views'][k]['regions'][area].get('mask')
            doc['views'][k] = r
            del h,z,fields
        print('Measured',s.name,s.target,k,*[round(doc['views'][k]['depth']['within']*100,3)
              for doc in bases.values()],flush=True)
    for m,doc in bases.items():
        doc['acceptance'] = score.certify(doc['views'])
        manifest(s,m).write_text(json.dumps(doc,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--check',action='store_true')
    args.add_argument('--methods',default=','.join(SWITCHES))
    args.add_argument('cases',nargs='+')
    opts = args.parse_args()
    verify()
    for arg in opts.cases:
        s = Source(*arg.split('/'))
        labels = opts.methods.split(',')
        if opts.check:
            check(s,labels)
        else:
            for method in labels:
                fit(s,method)
