"""Falsify inconsistent silhouettes under the original recovered poses."""
from common import HERE, ROOT, CACHE, read, sha, save, np
from dataclasses import replace
from pathlib import Path
from PIL import Image
from scipy.optimize import linprog
import sys
from depth.rays import interior,digest,View
from depth.visual_hull import Bounds,Outline
from depth.camera import Camera
from clay.observations import component,DENSE
from clay.score import windows
from experiment import FREEZE,verify
from render import Source
from turnaround.capture import plate
from scale_control import draw
from control import ellipsoid
import body
import free

MARGIN = np.sqrt(2.)+1.
GROUPS = {'main':DENSE[:8:2],'ring':DENSE[:8],'all':DENSE}
CUT = {'frame':None,'open':[0.,-1.,0.]}


def header():
    return dict(design=sha(FREEZE),protocol=sha(HERE/'outline-protocol.md'),
          program=sha(Path(__file__)),calculator=sha(ROOT/'pipeline/depth/visual_hull.py'),
          marginPixels=MARGIN,sets=GROUPS,openings=CUT)


def confirm(proof,limits,a,outlines,source):
    if proof is None:
        return
    x,y = proof['pixel']
    assert source[y,x]
    p = a.camera.unproject(np.array([x,y,0.]))
    zero,normal,offset = 0.,np.zeros(3),0.
    for q in proof['constraints']:
        o = outlines[q['view']]
        n,w = np.array(q['normal']),q['weight']
        assert w>=0 and q['view']!=a.name
        assert abs(n@o.camera.R[2])<1.e-10 and abs(np.linalg.norm(n)-1.)<1.e-10
        assert abs(n@o.camera.unproject(np.array([*q['contact'],0.]))-q['support'])<1.e-9
        pts = o.camera.unproject(np.column_stack([o.pixels,np.zeros(len(o.pixels))]))
        assert abs(max(pts@n)-q['support'])<1.e-9
        assert q['padding']==MARGIN/o.camera.scale
        zero += w
        normal += w*n
        offset += w*(q['support']+q['padding'])
    assert abs(zero-1.)<1.e-10 and abs(normal@a.camera.R[2])<1.e-10
    assert abs(normal@p-offset-proof['gap'])<1.e-8
    # Independent optimisation of a single ray. No reliance on the
    # projected mask or the identity of the declared pair of supports.
    mat = np.column_stack((limits.normals@a.camera.R[2],-np.ones(len(limits.heights))))
    rhs = limits.heights+limits.padding-limits.normals@p
    actual = linprog([0.,1.],mat,rhs,bounds=(None,None))
    assert actual.success and abs(proof['gap']-actual.x[1])<1.e-6
    proof['independentLP'] = float(actual.x[1])


def control():
    cases = {}
    u,tri = ellipsoid(500,[0.,0.,0.],[68.,108.,91.],roll=7.)
    cases['solid'] = u,tri,2.
    _,_,t,_,_,v,_=free.problem()
    used,inv = np.unique(t,return_inverse=True)
    cases['head'] = v[used],inv.reshape(t.shape),2.
    cases['body'] = (*body.dressed(),350.)
    report = header()
    report['cases'] = {}
    for key,(v,t,scale) in cases.items():
        v = v-.5*(v.min(0)+v.max(0))
        views = {}
        for i,k in enumerate(DENSE):
            yaw,pitch = ((-45*i,0.) if i<8 else ((0.,72.) if i==8 else (0.,-61.)))
            views[k] = draw(v,t,k,yaw,pitch,0.,scale)
        outlines = {k:Outline.from_mask(k,o.camera,o.foreground) for k,o in views.items()}
        cases_out = report['cases'][key] = dict(mesh=digest(v),triangles=digest(t),scale=scale,views={})
        for i,(k,a) in enumerate(outlines.items()):
            o = views[k]
            result = cases_out['views'][k] = dict(valid=int(o.valid.sum()),camera=a.camera.record())
            for tag,d in CUT.items():
                bounds = Bounds.collect([q for j,q in outlines.items() if j!=k],pixels=MARGIN,opening=d)
                failed = o.valid&~bounds.feasible(a)
                proof = bounds.witness(a,o.valid)
                confirm(proof,bounds,a,outlines,o.valid)
                result[tag] = dict(failed=int(failed.sum()),proof=proof)
                if failed.any():
                    print('Failure',key,k,tag,result[tag]['failed'],proof['required'],flush=True)
            if k=='front':
                other = replace(a,camera=Camera(a.camera.R,scale,a.camera.offset+[17.,0.,0.]))
                failed = o.valid&~bounds.feasible(other)
                proof = bounds.witness(other,o.valid)
                confirm(proof,bounds,other,outlines,o.valid)
                result['shifted'] = dict(failed=int(failed.sum()),proof=proof)
        rows = cases_out['views']
        print(key,sum(q['valid'] for q in rows.values()),'valid. Rejected',
            *[sum(q[k]['failed'] for q in rows.values()) for k in CUT],
            'with 17 px camera shift',rows['front']['shifted']['failed'],flush=True)
    save(HERE/'control/outline.json',report)
    for r in report['cases'].values():
        assert all(not q[k]['failed'] for q in r['views'].values() for k in CUT)
        assert r['views']['front']['shifted']['failed']>0


def scene(s):
    keys = dict(zip(DENSE,s.ring,strict=True))
    assert sha(plate(s.atlas))==s.raw['inputs']['sheet']
    masks = {}
    outlines = {}
    with Image.open(plate(s.atlas)) as img:
        for k,r in zip(DENSE,read(s.atlas/'review.json')['cells'],strict=True):
            mask = component(np.asarray(img.crop(r['crop']).convert('RGB')).min(2)<220)
            outlines[k] = Outline.from_mask(k,s.camera(keys[k]),mask)
            masks[k] = interior(mask)
            assert digest(masks[k])==s.raw['views'][keys[k]]['source']
    return keys,outlines,masks


def run(n,kind):
    s = Source(n,kind)
    keys,outlines,masks = scene(s)
    output = HERE/n/(kind+'-outline-test.json')
    cache = CACHE/n/'outlines'/kind
    cache.mkdir(parents=True,exist_ok=True)
    tolerance = read(HERE/'tolerances.json')['limits']['depth']['toleranceSpan']*s.fixture.span
    report = dict(**header(),source=sha(s.native/'registration.json'),cameras=sha(s.cal/'cameras.json'),
                  tolerance=tolerance,views={})
    for k,a in outlines.items():
        key = keys[k]
        domain = masks[k]
        with np.load(s.native/(key+'.npz'),allow_pickle=False) as rec:
            valid = rec['valid']
        assert digest(valid)==s.raw['views'][key]['mask'] and not (valid&~domain).any()
        r = report['views'][k] = dict(interior=int(domain.sum()),valid=int(valid.sum()),
                key=key,camera=a.camera.record(),mask=digest(domain),vertices=a.pixels,
                omitted=int((domain&~valid).sum()),groups={})
        arrays = {}
        for cut,d in CUT.items():
            previous = [np.zeros_like(domain) for _ in range(3)]
            groups = r['groups'][cut] = {}
            for tag,group in GROUPS.items():
                others = [outlines[j] for j in group if j!=k]
                bounds = Bounds.collect(others,pixels=MARGIN,opening=d)
                proof = bounds.witness(a,domain)
                confirm(proof,bounds,a,outlines,domain)
                item = groups[tag] = dict(witnesses=[p.name for p in others],supportPlanes=len(bounds.heights),
                                         proof=proof,levels=[])
                before = domain
                for i in range(3):
                    rejected = domain&~bounds.feasible(a,tolerance*i)
                    assert not (rejected&~before).any() and not (previous[i]&~rejected).any()
                    if proof:
                        assert (proof['gap']>tolerance*i+1.e-8)==bool(rejected.any())
                    else:
                        assert not rejected.any()
                    delta = rejected&~previous[i]
                    item['levels'].append(dict(margin=tolerance*i,failed=int(rejected.sum()),
                        validFailed=int((valid&rejected).sum()),extra=int(delta.sum()),
                        validExtra=int((valid&delta).sum()),mask=digest(rejected)))
                    if cut=='open' and i==1:
                        arrays[tag] = rejected
                    before = previous[i] = rejected
        # The masks above are final. Only now attach the fixed anatomical labels.
        view = View(k,a.camera,np.zeros(domain.shape,'f'),domain)
        r['regions'] = {}
        for label,region in windows(view,s.fixture,domain).items():
            if region is None:
                continue
            _,box,m = region
            r['regions'][label] = dict(interior=int(m.sum()),valid=int((valid[box]&m).sum()),
              failures={tag:int((test[box]&m).sum()) for tag,test in arrays.items()},
              validFailures={tag:int((test[box]&m&valid[box]).sum()) for tag,test in arrays.items()})
        np.savez_compressed(cache/(k+'.npz'),**arrays)
        f = r['groups']['open']
        print(n,kind,k,r['interior'],'at T',*[q['levels'][1]['failed'] for q in f.values()],
               'at 2T',f['all']['levels'][2]['failed'],'gap',round(f['all']['proof']['gap'],3),flush=True)
    save(output,report)


if __name__=='__main__':
    verify()
    for entry in sys.argv[1:]:
        if entry=='control':
            control()
        else:
            run(*entry.split('/'))
