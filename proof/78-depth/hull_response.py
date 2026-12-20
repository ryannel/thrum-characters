"""Apply the identical calibrated change to the new silhouette experiment."""
from unittest.mock import patch
import sys
from common import HERE,CACHE,read,sha,save
from revisions import balance
from turnaround import fields
from intervention import intervention
from render import Source
from response import changes,measure
import hull_fit


def run(name,kind):
    policy = hull_fit.verify()
    source = Source(name,kind)
    prefix = HERE/name/'intervention'
    old = prefix/(kind+'-reserve.json')
    previous = read(old)
    inputs = read(prefix/(kind+'-extra.json'))
    values,diag,panels,reg = intervention(source.path,source.cal)
    assert diag==previous['edit']==inputs['perturbations'] and source.reg==reg
    assert sha(source.cal/'cameras.json')==inputs['calibration']
    assert sha(source.native/'registration.json')==inputs['native']
    base = read(HERE/name/'hull'/(kind+'.json'))
    before = hull_fit.path(name,kind)
    root = CACHE/name/'edits'/kind
    parent = root/'reserve/clay.glb'
    after = root/'hull/clay.glb'
    assert base['glb']==sha(before) and base['design']==policy
    assert previous['measurement']['edited']==sha(parent)
    assert previous['measurement']['base']==base['intermediate']
    print(name,kind,'from',sha(parent),flush=True)
    with changes(source,values),patch.object(balance,'measurement',fields.measurement):
        fit = hull_fit.fit(source,parent,after)
    result = measure(source,values,panels,before,after)
    assert sha(source.native/'registration.json')==inputs['native']
    record = dict(policy=sha(hull_fit.SEAL),program=sha(HERE/'hull_response.py'),
                  source=sha(old),edit=diag,checked=fit,measurement=result)
    save(prefix/(kind+'-hull.json'),record)
    print(name,kind,'complete',sha(after),flush=True)


if __name__=='__main__':
    for job in sys.argv[1:]:
        run(*job.split('/'))
