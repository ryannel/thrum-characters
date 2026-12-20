"""One unchanged measurement and rig procedure for subsequent ablations."""
from common import np,HERE,ROOT,CACHE,read,sha,save
from depth.rays import digest
from render import Source
from compare import check_export
from clay import score,depth_fit
from clay.verify import Rig
from sculpt.finish import fit as finish
from experiment import FREEZE
from trace import surface,profile
from leverage import samples,readout,summary
from runpy import run_path
from turnaround.fields import measurement
from dataclasses import asdict
import profiles


def location(n,kind,variant):
    return CACHE/n/variant/kind/'clay.glb'


def run(n,kind,variant,program,customize,dependencies=(),*,count=10):
    s=Source(n,kind)
    file=location(n,kind,variant)
    if count==10:
        parent='ten-checked' if kind=='saved' else 'direct-checked'
    elif count==4:
        parent='four-checked' if kind=='saved' else 'directFour-checked'
    else:
        raise ValueError('Unregistered baseline')
    final=file.with_name('checked')/'clay.glb'
    record=dict(design=sha(FREEZE),protocol=sha(HERE/program),program=sha(HERE/'isolated.py'),
        dependencies={str(p.relative_to(ROOT)):sha(p) for p in dependencies},
        method=parent,parent=sha(check_export(n,parent)),published=False,steps=[],shape={})
    def trace(label,v,t):
        record['shape'][label]=surface(v,t)
        print(n,kind,label,profile(record['shape'][label]),flush=True)
    with customize(s,record):
        fit=depth_fit.fit(s.path,s.cal,file,count=count,native=s.native,trace=trace)
    assert fit['recipe']==asdict(depth_fit.Recipe())==read(FREEZE)['design']['recipe']
    assert fit['calibration']==s.raw['calibration'] and fit['native']==sha(s.native/'registration.json')
    assert fit['sha256']==sha(file)
    checked=finish(file,s.cal,final)
    trace('GLB',*Rig(final).parts['Skin'])
    probes=readout(*Rig(final).parts['Skin'],samples(s))
    for label,row in probes.items():
        print('Height',label,float(summary(row['z'])['height']),flush=True)
    sweep=run_path(str(HERE/'motion.py'))['certify'](final)
    assert sweep['passed'] and sweep['glb']==checked['sha256']==sha(final)
    record.update(fit=fit,checked=checked,sections=record['shape']['GLB'],probes=probes,sweep=sweep)
    save(HERE/n/variant/(kind+'.json'),record)


def evaluate(n,kind,variant):
    s=Source(n,kind)
    final=location(n,kind,variant).with_name('checked')/'clay.glb'
    file=HERE/n/variant/(kind+'.json')
    data=read(file)
    parent=data['method']
    assert data['checked']['sha256']==sha(final) and data['program']==sha(HERE/'isolated.py')
    assert all(sha(ROOT/k)==v for k,v in data['dependencies'].items())
    assert data['parent']==sha(check_export(n,parent))
    limits=read(HERE/'tolerances.json')['limits']
    rows=dict(fit=sha(file),glb=sha(final),parent=data['parent'],published=False,limits=limits,
        calibration=data['fit']['calibration'],evidence=data['fit']['native'],views={},changes={})

    def test(src,keys,out):
        geom=src.fixture.geometry(final)
        for key in keys:
            obs=measurement(src.native,key,src.raw,normals=True)
            dom=src.domain(key)[0]
            roi=score.windows(obs,src.fixture,dom)
            result,fields,h,z=score.measure(obs,geom,dom,roi,limits,src.fixture.span)
            result['renderedDigest']=digest(np.where(h>=0,z,np.nan))
            out[key]=result
            before=src.report(parent,key)
            delta={k:result[k]['within']-before[k]['within'] for k in ('depth','local','fine')}
            if src is s:
                prev=s.values(key,parent,'renderedMm')
                assert digest(prev)==before['renderedDigest']
                delta['lost']=int((obs.valid&np.isfinite(prev)&(h<0)).sum())
                delta['gained']=int((obs.valid&~np.isfinite(prev)&(h>=0)).sum())
                assert delta['gained']-delta['lost']==before['depth']['missing']-result['depth']['missing']
                rows['changes'][key]=delta
                del prev
            print(n,kind,src.target,key,'delta pp',np.round([100*delta[k] for k in ('depth','local','fine')],4),
                  'lost',delta.get('lost'),'gained',delta.get('gained'),flush=True)
            del fields,h,z
    test(s,s.raw['views'],rows['views'])
    if kind=='direct':
        rows['held']={}
        test(Source(n,'saved'),['front'],rows['held'])
    rows['acceptance']=score.certify(rows['views'])
    rows['outline']=profiles.compare(s,{variant:final})
    save(file.with_name(kind+'-scores.json'),rows)
