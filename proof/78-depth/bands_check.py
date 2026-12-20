"""Verify every follow-up export. Re-establish clearance after a changed surface."""
from common import HERE,CACHE,read,sha,save,np
from compare import check_export
from data import paths
from fields import native
from clay import rig,score
from clay.fit import safety,validate_motion
from clay.verify import Rig,rig_checks
from sculpt import sockets,finish
from turnaround.workflow import compare
from turnaround.fields import measurement
from runpy import run_path
from refine import design
from experiment import SOURCES,verify
from trace import surface
import sys

# The repository also has a pipeline/motion.py for speech and gait.
certify = run_path(str(HERE/'motion.py'))['certify']


def check(name,kind):
    method = 'ten' if kind=='saved' else 'direct'
    old = check_export(name,method+'-checked')
    folder = CACHE/name/'bands'/method
    source = folder/'clay.glb'
    notes = HERE/name/'bands'
    parent = read(HERE/name/'scores'/kind/(method+'-checked.json'))
    cal = paths(name,kind)[-1]
    raw = native(name,kind)
    reg = read(cal/'cameras.json')
    _,span,p,body,joints,parts,eyes = finish.inputs(old,cal)
    original,changed = Rig(old),Rig(source)
    v,t = changed.parts['Skin']
    assert np.array_equal(t,parts[0].t)
    before = sockets.verify(changed,body,eyes,p,span,require=False)
    report = dict(original=sha(old),trial=sha(source),design=design(),before=before,published=False)
    print(name,method,'before',[v['intersections'] for v in before['poses']['Rest']],flush=True)
    file = folder/'verified/clay.glb'
    file.parent.mkdir(exist_ok=True)
    if not before['clear']:
        # Retreat a colliding insert only. No rest vertex or pose changes.
        safe = sockets.seat(v,t,sockets.outside(body,t),eyes)
        adjusted = [a if a[0][2]<b[0][2] else b for a,b in zip(safe,eyes,strict=True)]
    else:
        adjusted = eyes
        assert read(notes/(method+'.json'))['design']==report['design']
    report['translationMm'] = [float(a[0][2]-b[0][2]) for a,b in zip(adjusted,eyes)]
    parts[0].v = v
    parts.append(rig.eyeballs(adjusted,joints))
    rig.export(file,joints,parts)
    back = Rig(file)
    finish.check_parts(back,parts)
    assert np.array_equal(back.parts['Skin'][0],v)
    assert back.names==original.names and all(np.array_equal(w,original.weights[k][j])
        for k,r in back.weights.items() for j,w in r.items())
    report['glb'] = sha(file)
    report['after'] = sockets.verify(back,body,adjusted,p,span)
    assert all(o['n']>0 and not o['satellitePx'] for o in report['after']['optical'])
    report['safety'] = safety(original.parts['Skin'][0],v,t)
    assert report['safety']['ok']
    report['rig'] = rig_checks(file,True)
    validate_motion(report['rig'])
    report['section'] = surface(v,t)
    with np.load(old.with_name('cage.npz'),allow_pickle=False) as rec:
        neutral = rec['subdivision']
    np.savez(file.with_name('cage.npz'),body=body,subdivision=neutral,offsets=v-neutral,
             centres=np.array([c for c,r,i in adjusted]),radii=np.array([r for c,r,i in adjusted]),
             rings=np.array([i for c,r,i in adjusted]))
    report['sweep'] = certify(file)
    assert report['sweep']['passed']
    print(name,method,'verified',report['translationMm'],sha(file),flush=True)
    if report['glb']==report['trial'] and before['clear']:
        result = read(notes/(method+'-scores.json'))
    else:
        result = compare(file,reg,cal,read(raw/'registration.json'),raw,read(HERE/'tolerances.json')['limits'])
    assert result['glb']==report['glb']
    assert all(result[k]==parent[k] for k in ('calibration','evidence','limits'))
    fixture = score.Fixture.load(cal,reg)
    test = fixture.geometry(file)[0]
    report['coverage'] = {}
    for key,r in result['views'].items():
        view = measurement(raw,key)
        archive = HERE/parent['views'][key]['archive']['file']
        with np.load(archive,allow_pickle=False) as rec:
            hits = np.isfinite(rec['renderedMm'])
        seen = view.render(*test)[0]>=0
        new = int((view.valid&~hits&seen).sum())
        lost = int((view.valid&hits&~seen).sum())
        assert not lost and new==r['depth']['covered']-parent['views'][key]['depth']['covered']
        report['coverage'][key] = dict(gained=new,lost=lost)
        print(name,method,key,'gained',new,'lost',lost,'percentage points',
              *[round(100*(r[k]['within']-parent['views'][key][k]['within']),5)
                for k in ('depth','local','fine')],flush=True)
    save(notes/(method+'-verified.json'),report)
    save(notes/(method+'-verified-scores.json'),result)


if __name__=='__main__':
    verify()
    assert design()==read(HERE/'bands-design.json')['design']
    for task in sys.argv[1:]:
        check(*task.split('/'))
