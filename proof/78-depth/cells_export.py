"""Count original GLB hits that also fit the remaining complete silhouettes."""
import sys
from pathlib import Path
from PIL import Image
from common import HERE,ROOT,read,sha,np,save
from cells import MARGIN,meta,DENSE,measurement,plate,interior,component
from cells_readback import classified,classification
from compare import check_export
from clay.score import windows
from depth.rays import digest
from depth.intervals import Cells
from depth.evaluate import residual
from render import Source

CASES = dict(saved=['legacy','disabled','off','four','ten','ten-checked'],
             direct=['directOff','directFour','direct','direct-checked'])


def test_points(view,z,chosen,targets):
    y,x = np.nonzero(chosen)
    out = np.zeros_like(chosen)
    for begin in range(0,len(y),65536):
        sl = slice(begin,begin+65536)
        pts = view.camera.unproject(np.column_stack((x[sl],y[sl],z[y[sl],x[sl]])))
        good = np.ones(len(pts),bool)
        for t in targets:
            good &= t.contains(pts)
        out[y[sl],x[sl]] = good
    return out


def counts(include,codes,hit,within,both,reference):
    result = {}
    for value,group in ((1,'possible'),(2,'measuredConflict'),(3,'outlineConflict'),(4,'unresolved')):
        use = include&(codes==value)
        result[group]=dict(valid=int(use.sum()),missing=int((use&~hit).sum()),
            depth=int((use&within).sum()),joint=int((use&both).sum()))
    assert not result['unresolved']['valid']
    assert sum(r['depth'] for r in result.values())==reference['agreeing']
    assert not result['measuredConflict']['joint'] and not result['outlineConflict']['joint']
    return result


def run(n,kind):
    s = Source(n,kind)
    original = HERE/n/(kind+'-cells.json')
    doc = read(original)
    assert doc['code']==meta()['code'] and doc['program']==sha(HERE/'cells.py')
    tol = doc['tolerance']
    results = dict(rays=sha(original),program=sha(Path(__file__)),views={})
    assert sha(plate(s.atlas))==s.reg['inputs']['sheet']
    targets = {}
    with Image.open(plate(s.atlas)) as img:
        for k,r in zip(s.ring,read(s.atlas/'review.json')['cells'],strict=True):
            mask = component(np.asarray(img.crop(r['crop']).convert('RGB')).min(2)<220)
            assert digest(interior(mask))==s.raw['views'][k]['source']
            targets[k] = Cells.from_mask(s.camera(k),mask,pixels=MARGIN,margin=tol)
    meshes = {m:s.fixture.geometry(check_export(n,m))[0] for m in CASES[kind]}
    results['models'] = {m:sha(check_export(n,m)) for m in meshes}
    for k,item in doc['views'].items():
        key = item['key']
        tested = CASES[kind] if k in ('front','left','rear','right','portrait') else CASES[kind][-1:]
        peers = [t for j,t in targets.items() if j!=key]
        view=measurement(s.native,key,s.raw)
        dom,valid,maps=classified(s,k,('all',))
        codes=classification(dom,valid,maps,'all')
        rois=windows(view,s.fixture,dom)
        rows=results['views'][k]={}
        for m in tested:
            reference=s.report(m,key)
            h,_,z=view.render(*meshes[m])
            assert reference['renderedDigest']==digest(np.where(h>=0,z,np.nan))
            within=abs(residual(view,h,z))<=tol
            assert np.count_nonzero(within)==reference['depth']['agreeing']
            # Test the first hit at its actual GLB depth, never substitute a
            # different admissible point from the independent ray search.
            both=test_points(view,z,within,peers)
            summary=counts(valid,codes,h>=0,within,both,reference['depth'])
            r=rows[m]=dict(original=reference['renderedDigest'],within=digest(within),
                           combined=digest(both),groups=summary,regions={})
            for label,region in rois.items():
                if region is None:
                    continue
                _,box,mask=region
                r['regions'][label]=counts(mask&valid[box],codes[box],h[box]>=0,
                    within[box],both[box],reference['regions'][label]['depth'])
            print(n,kind,k,m,'inside interval',int(within.sum()),'also in silhouettes',
                 int(both.sum()),'of',int(valid.sum()),flush=True)
    save(HERE/n/(kind+'-joint.json'),results)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        run(*arg.split('/'))
