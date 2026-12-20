"""Paired recovery on the late passes with a controlled range-only change.

Reuse the original edited runs on saved evidence. On a replacement sheet,
construct the same intervention in its independently fixed cameras. All
scoring is by actual GLB re-import, with no change to the input files.
"""
import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from unittest.mock import patch
import cv2
from common import HERE,ROOT,CACHE,read,sha,np,save
from intervention import FEATURES,intervention,response
from experiment import verify
from compare import check_export
from clay import balance,registration,depth_fit
from sculpt import finish
from turnaround import fields,support
from render import Source
from band_views import records,MODELS
from depth.rays import digest


@contextmanager
def changes(s,values):
    """Edit decoded range only, after validating original images and camera seals."""
    packed = registration.load
    native = fields.measurement

    def load(*a,**kw):
        raw,p,points,panels,report = packed(*a,**kw)
        assert s.reg==report
        for key,o in panels.items():
            o.depth = o.depth+values[key]
        return raw,p,points,panels,report

    def observed(dest,key,*a,**kw):
        assert dest==s.native
        view = native(dest,key,*a,**kw)
        step = values[key]*s.reg['views'][key]['calibration']['scale']
        delta = cv2.warpAffine(step,np.float32([[.25,0,-.375],[0,.25,-.375]]),view.z.shape[::-1],
                              flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
        return replace(view,z=view.z+delta)

    with ExitStack() as stack:
        stack.enter_context(patch.object(registration,'load',load))
        for module in (fields,support,balance):
            stack.enter_context(patch.object(module,'measurement',observed))
        yield


def measure(s,values,panels,before,after):
    result = dict(base=sha(before),edited=sha(after))
    for k in ('front','atlasFront') if s.close else ('front',):
        row = s.reg['views'][k]
        view = registration.metric_view(k,panels[k],row)
        change = values[k]*row['calibration']['scale']
        report = response(before,after,view,s.fixture.span,change,s.fixture)
        result[k] = report
        print(k,'coefficients',*[round(report[f]['coefficient'],6) for f in FEATURES],
              'remote p95',round(report['remoteP95Mm'],6),'visibility',report['changedVisibility'],flush=True)
    return result


def base_run(s,diag,root,method):
    reference = check_export(s.name,method)
    if s.target=='saved':
        after = CACHE/s.name/'control'/method/'clay.glb'
        log = read(HERE/s.name/'intervention'/(method+'.json'))
        assert sha(after)==log['edited'] and sha(reference)==log['base']
        assert diag==log['maps'] and log['calibration']==sha(s.cal/'cameras.json')
    else:
        after = root/method/'clay.glb'
        rec = read(reference.with_name('report.json'))
        opts = depth_fit.Recipe(**rec['recipe'])
        result = depth_fit.fit(s.path,s.cal,after,count=len(rec['views']),native=s.native,recipe=opts)
        assert result['inputs']==rec['inputs'] and result['native']==rec['native']
        assert result['calibration']==rec['calibration'] and result['recipe']==rec['recipe']
        if not opts.use_depth and sha(reference)!=sha(after):
            raise AssertionError('Disabled depth affected the GLB')
    return reference,after


def run(name,kind):
    verify()
    s = Source(name,kind)
    method = MODELS[kind]
    values,diag,panels,reg = intervention(s.path,s.cal)
    root = CACHE/name/'edits'/kind
    limits = read(HERE/'tolerances.json')['limits']
    doc = dict(calibration=sha(s.cal/'cameras.json'),native=sha(s.native/'registration.json'),
               perturbations=diag,placement=FEATURES,program=sha(HERE/'response.py'),versions={})
    out = HERE/name/'intervention'/(kind+'-extra.json')
    runs = doc['versions']
    print(name,kind,flush=True)
    with changes(s,values):
        for raw in ([method] if s.close else ['directOff','directFour',method]):
            print('Source fit',raw,flush=True)
            a,b = base_run(s,diag,root,raw)
            runs[raw] = measure(s,values,panels,a,b)
            if s.close:
                previous = read(HERE/name/'intervention'/(raw+'.json'))
                assert all(previous[k]==v for k,v in runs[raw].items())
        checked = root/'checked/clay.glb'
        eye = finish.fit(b,s.cal,checked)
        assert eye['after']['clear'] and not eye['published']
        runs['checked'] = measure(s,values,panels,check_export(name,method+'-checked'),checked)
        save(out,doc)
        for key in ('chords','balanced','visibility'):
            print('Extra',key,flush=True)
            before,_,_,_ = records(name,method,key)
            target = root/key/'clay.glb'
            votes = None
            if key=='visibility':
                votes = support.prepare(s.native,s.raw,root/'votes',limits,reg['span'],10)
                doc['newVotes'] = votes.manifest
                assert votes.manifest['views']['front']['depth']!=s.raw['views']['front']['reference']
            info = balance.fit(s.path,s.cal,s.native,checked,target,limits,
                               support=votes,directional=key=='chords')
            assert info['after']['clear'] and not info['published']
            assert info['parent']==sha(checked) and info['sha256']==sha(target)
            runs[key] = measure(s,values,panels,before,target)
            save(out,doc)
    assert doc['native']==sha(s.native/'registration.json')
    print(name,kind,'complete',sha(out),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks',nargs='+')
    for item in parser.parse_args().tasks:
        run(*item.split('/'))
