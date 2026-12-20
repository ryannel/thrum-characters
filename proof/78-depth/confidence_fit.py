"""One-off causal test of suppressing the direct force of rejected ranges."""
from collections import Counter
from dataclasses import replace
from time import monotonic
from unittest.mock import patch
from common import HERE,ROOT,CACHE,read,sha,np,save
from cells_readback import classified,classification
from experiment import FREEZE,verify
from clay import depth_fit
from clay.verify import Rig
from depth.rays import digest
from depth import fusion
from sculpt.finish import fit as finish
from runpy import run_path
from compare import check_export
from render import Source
from trace import surface,profile
import sys


def modified(view,conflict):
    """Use only the nominated direct range term. Preserve support and tangents."""
    if conflict.shape==view.z.shape:
        usable = ~conflict
    else:
        h,w = view.z.shape
        y,x = conflict.shape
        if abs(4*h-y)>2 or abs(4*w-x)>2:
            raise ValueError('Unregistered source resolution')
        drop = np.zeros((h*4,w*4),bool)
        drop[:y,:x] = conflict[:4*h,:4*w]
        usable = 1.-drop.reshape(h,4,w,4).mean(axis=(1,3))
    c = view.range_confidence
    scale = usable.astype(float) if c is None else usable*c
    revised = replace(view,range_confidence=scale)
    assert all(getattr(revised,k) is getattr(view,k) for k in ('camera','z','valid','confidence','normal'))
    return revised


def location(n,kind):
    return CACHE/n/'conflicts'/kind/'clay.glb'


def manifest(n,kind):
    return HERE/n/'conflicts'/(kind+'.json')


def run(n,kind):
    s = Source(n,kind)
    then = monotonic()
    evidence = HERE/n/(kind+'-cells.json')
    source = read(evidence)
    assert source['design']==sha(FREEZE)
    assert source['tolerance']==s.fixture.span*read(HERE/'tolerances.json')['limits']['depth']['toleranceSpan']
    parent = 'ten-checked' if kind=='saved' else 'direct-checked'
    target = location(n,kind)
    baseline = check_export(n,parent)
    track = dict(design=sha(FREEZE),protocol=sha(HERE/'confidence-protocol.md'),
          evidence=sha(evidence),code=sha(HERE/'confidence_fit.py'),readback=sha(HERE/'cells_readback.py'),
          parent=sha(baseline),published=False,changes={},phases={})
    conflicts = {}
    for k,item in source['views'].items():
        key = item['key']
        domain,valid,maps = classified(s,k,('all',))
        conflicts[key] = classification(domain,valid,maps,'all')==2
        total = int(conflicts[key].sum())
        assert total==item['groups']['all']['rangeOnly']
        track['changes'][key]=dict(dropped=total,digest=digest(conflicts[key]),uses=[])
    del domain,valid,maps
    def trace(phase,v,t):
        track['phases'][phase]=surface(v,t)
        print(n,kind,phase,'width',profile(track['phases'][phase]),flush=True)
    real = fusion.moments
    def moments(v,t,normals,o,settings,occluder=None):
        next_view=modified(o,conflicts[o.name])
        active=next_view.range_confidence
        earlier=o.range_confidence
        changed=(active<1.) if earlier is None else active<earlier
        track['changes'][o.name]['uses'].append(dict(native=o.valid.shape==conflicts[o.name].shape,
               changed=int((changed&o.valid).sum()),valid=int(o.valid.sum()),
               lost=int((changed&o.valid&(active==0.)).sum())))
        return real(v,t,normals,next_view,settings,occluder)
    # No production hook. The unchanged native depth and normal arrays
    # enter the same moments, contour terms and local residual filters.
    with patch.object(fusion,'moments',moments):
        fit = depth_fit.fit(s.path,s.cal,target,count=10,trace=trace,native=s.native)
    assert fit['recipe']==read(FREEZE)['design']['recipe']
    assert fit['calibration']==source['cameras'] and fit['native']==source['source']
    assert fit['sha256']==sha(target) and not fit['published']
    for k,r in track['changes'].items():
        ct = Counter(q['native'] for q in r['uses'])
        assert ct[True]==fit['recipe']['fine_iterations']
        assert ct[False]==fit['recipe']['iterations']+(fit['recipe']['anchor_iterations']
                    if k in ('front','atlasFront') else 0)
        assert all(q['changed']<=q['valid'] for q in r['uses'])
    final = target.with_name('checked')/'clay.glb'
    track['fit'] = fit
    track['checked'] = finish(target,s.cal,final)
    trace('GLB',*Rig(final).parts['Skin'])
    track['sweep'] = run_path(str(HERE/'motion.py'))['certify'](final)
    track['elapsed'] = monotonic()-then
    save(manifest(n,kind),track)
    assert track['sweep']['glb']==sha(final) and track['sweep']['passed']
    print(n,kind,'checked',sha(final),round(track['elapsed'],2),'seconds',flush=True)


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        run(*arg.split('/'))
