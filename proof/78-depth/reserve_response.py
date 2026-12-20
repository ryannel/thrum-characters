"""Paired range edit on the frozen coverage experiment and its verified parents."""
import sys
from unittest.mock import patch
from common import HERE,CACHE,read,sha,save
from depth import chords,retention,envelope
from revisions import balance
from turnaround import fields
from intervention import intervention
from render import Source
from response import changes,measure
import reserve_fit


def run(name,kind):
    policy = reserve_fit.verify()
    s = Source(name,kind)
    limits = read(HERE/'tolerances.json')['limits']
    length = max(r.get('sigmaSpan',0) for r in limits.values())*s.fixture.span
    prefix = HERE/name/'intervention'
    source = prefix/(kind+'-extra.json')
    verified = read(source)
    values,diag,panels,reg = intervention(s.path,s.cal)
    assert diag==verified['perturbations'] and s.reg==reg
    assert sha(s.cal/'cameras.json')==verified['calibration']
    assert sha(s.native/'registration.json')==verified['native']
    base = read(HERE/name/'reserve'/(kind+'.json'))
    before = reserve_fit.path(name,kind)
    old = verified['versions']['checked']
    root = CACHE/name/'edits'/kind
    parent = root/'checked/clay.glb'
    after = root/'reserve/clay.glb'
    assert base['glb']==sha(before) and base['design']==policy
    assert old['edited']==sha(parent) and old['base']==base['parent']
    print(name,kind,'from',sha(parent),flush=True)

    def restore(v,trial,t,stream,radius,*,store):
        return retention.retain(v,trial,t,stream,length,store=store)

    with changes(s,values), patch.object(balance,'measurement',fields.measurement), \
         patch.object(chords,'constraints',retention.constraints),patch.object(envelope,'retain',restore):
        fit,terms = reserve_fit.solve(s,'guarded',parent,after,limits)
    for row in fit['trials']:
        row['reach'] = length
    assert fit['parent']==sha(parent) and fit['sha256']==sha(after)
    assert fit['after']['clear'] and fit['safety']['ok'] and not fit['published']
    result = measure(s,values,panels,before,after)
    assert sha(s.native/'registration.json')==verified['native']
    record = dict(policy=sha(reserve_fit.SEAL),program=sha(HERE/'reserve_response.py'),
                  source=sha(source),edit=verified['perturbations'],checked=fit,terms=terms,measurement=result)
    save(prefix/(kind+'-reserve.json'),record)
    print(name,kind,'complete',sha(after),flush=True)


if __name__=='__main__':
    for job in sys.argv[1:]:
        run(*job.split('/'))
