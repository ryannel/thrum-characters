"""Isolate the effect of confidence outside the starting silhouette."""
from unittest.mock import patch
import sys
import time
from common import HERE, CACHE, read, save, sha, np, ROOT
from compare import check_export
from experiment import FREEZE,verify
from data import paths
from fields import native
from clay import depth_fit,registration
from clay.rig import Surface
from clay.verify import Rig
from sculpt.finish import fit as finish
from depth.frontier import extend
from turnaround.workflow import compare
from trace import surface,profile


def run(name,kind):
    then = time.monotonic()
    folder,_,_,cal = paths(name,kind)
    reg = read(cal/'cameras.json')
    raw = read(native(name,kind)/'registration.json')
    limits = read(HERE/'tolerances.json')['limits']
    historical = depth_fit.observations
    changed = {}

    def extended(body,panels,report,*a,**kw):
        base = Surface(body)
        v = base.smooth(body)
        t = registration.head_triangles(v,base.tri,report['span'])
        views = []
        for o in historical(body,panels,report,*a,**kw):
            hit = o.render(v,t)[0]
            updated = extend(o,hit)
            assert all(getattr(o,k) is getattr(updated,k) for k in ('z','normal','camera','valid','range_confidence'))
            changed[o.name] = int(((o.confidence!=updated.confidence)&o.valid).sum())
            views.append(updated)
        return views

    target = CACHE/name/'continued'/kind/'clay.glb'
    # Single controlled change to the original sealed solve, including the
    # native pass. The original source and observations stay unchanged.
    with patch.object(depth_fit,'observations',extended):
        fit = depth_fit.fit(folder,cal,target,native=native(name,kind))
    assert fit['recipe']==read(FREEZE)['design']['recipe']
    parent = 'ten' if kind=='saved' else 'direct'
    old = check_export(name,parent+'-checked')
    final = target.parent/'checked/clay.glb'
    safety = finish(target,cal,final)
    sections = surface(*Rig(final).parts['Skin'])
    print('Profile',profile(sections),'mm',sha(final),flush=True)
    root = HERE/name/'continued'
    save(root/(kind+'.json'),dict(design=sha(FREEZE),changed=changed,fit=fit,checked=safety,
        extension=sha(ROOT/'pipeline/depth/frontier.py'),parent=sha(old),sections=sections,
        elapsed=time.monotonic()-then))
    scores = compare(final,reg,cal,raw,native(name,kind),limits)
    save(root/(kind+'-scores.json'),scores)
    previous = read(HERE/name/'scores'/kind/(parent+'-checked.json'))
    for k,row in scores['views'].items():
        values = [row['depth']['coverage']-previous['views'][k]['depth']['coverage']]
        for key in ('depth','local','fine'):
            assert previous['views'][k][key]['valid']==row[key]['valid']
            values.append(row[key]['within']-previous['views'][k][key]['within'])
        print('Change',k,'in pp',np.round(np.array(values)*100,4),flush=True)


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        run(*arg.split('/'))
