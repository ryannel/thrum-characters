"""Remove only the binary switch term on one continuous projected sheet."""
from common import np,HERE,CACHE,read,sha,save
from crossing_terms import Audit
from experiment import FREEZE,verify
from leverage import samples,readout,summary
from render import Source
from compare import check_export
from clay import score
from clay.depth_fit import Recipe
from clay.verify import Rig
from sculpt.finish import fit as finish
from trace import surface,profile
from turnaround.fields import measurement
from depth.rays import digest
from runpy import run_path
import profiles
import sys


def location(n,kind):
    return CACHE/n/'crossings'/kind/'clay.glb'


def run(n,kind):
    s=Source(n,kind)
    checker=Audit(s,exclude=True)
    file=location(n,kind)
    fit=checker.run(s,file)
    parent='ten-checked' if kind=='saved' else 'direct-checked'
    final=file.with_name('checked')/'clay.glb'
    checked=finish(file,s.cal,final)
    sections=surface(*Rig(final).parts['Skin'])
    print('Widths',profile(sections),'mm',flush=True)
    probes=readout(*Rig(final).parts['Skin'],samples(s))
    for label,record in probes.items():
        print('Height',label,float(summary(record['z'])['height']),flush=True)
    sweep=run_path(str(HERE/'motion.py'))['certify'](final)
    assert sweep['passed'] and sweep['glb']==checked['sha256']==sha(final)
    assert fit['recipe']==read(FREEZE)['design']['recipe']
    assert fit['calibration']==s.raw['calibration'] and fit['native']==sha(s.native/'registration.json')
    report=dict(design=sha(FREEZE),protocol=sha(HERE/'crossings-protocol.md'),program=sha(HERE/'crossing_fit.py'),
         detector=sha(HERE/'crossings.py'),rows=sha(HERE/'crossing_terms.py'),parent=sha(check_export(n,parent)),
         fit=fit,checked=checked,sections=sections,probes=probes,steps=checker.log,sweep=sweep,published=False)
    save(HERE/n/'crossings'/(kind+'.json'),report)


def evaluate(n,kind):
    s=Source(n,kind)
    final=location(n,kind).with_name('checked')/'clay.glb'
    file=HERE/n/'crossings'/(kind+'.json')
    data=read(file)
    parent='ten-checked' if kind=='saved' else 'direct-checked'
    assert data['checked']['sha256']==sha(final) and data['program']==sha(HERE/'crossing_fit.py')
    assert data['rows']==sha(HERE/'crossing_terms.py') and data['detector']==sha(HERE/'crossings.py')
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
    rows['outline']=profiles.compare(s,{'connected':final})
    save(file.with_name(kind+'-scores.json'),rows)


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        if arg.startswith('--'):
            continue
        if '--evaluate' not in sys.argv:
            run(*arg.split('/'))
        if '--fit' not in sys.argv:
            evaluate(*arg.split('/'))
