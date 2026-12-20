"""Read back the area-change trial and independently stratify its measurements."""
import sys
from common import HERE,ROOT,CACHE,read,sha,np,save
from native_peers import policy,codes
from render import Source
from peer_score import summarize
from compare import BANDS,check_export
from paired_balance import METHODS
from profile_report import evaluate_close
from report import order
from turnaround.fields import measurement
from clay import score
from depth import evaluate
import visibility


def records(name,kind,variant):
    if (name not in read(HERE/'cases.json') or kind not in METHODS
            or variant not in ('boundary','visibility','chords','reserve','hull','mutual','contours')):
        raise ValueError('Unlisted trial')
    folder = HERE/name/variant
    path = CACHE/name/variant/METHODS[kind]/'clay.glb'
    note = read(folder/(kind+'.json'))
    data = read(folder/(kind+'-scores.json'))
    checked = note['checked']
    sweep = note['sweep']
    reference = sha(check_export(name,METHODS[kind]+'-checked'))
    if variant=='contours':
        import shape_fit
        path,_,_,_=shape_fit.records(name,kind)
        reference=note['parent']
    elif variant=='mutual':
        import mutual_fit
        path=mutual_fit.path(name,kind)
        assert note['source']==kind and note['parent']==reference
        assert note['design']==mutual_fit.design()
    elif variant=='hull':
        import hull_fit,reserve_fit
        assert path==hull_fit.path(name,kind)
        assert note['role']==variant and note['source']==kind
        assert note['design']==hull_fit.verify()
        previous = read(HERE/name/'reserve'/(kind+'.json'))
        assert previous['parent']==note['parent']==reference
        assert previous['glb']==note['intermediate']==sha(reserve_fit.path(name,kind))
        assert not any(c['lost'] for c in note['additional'].values())
        reference = previous['glb']
    elif variant=='reserve':
        import reserve_fit
        assert path==reserve_fit.path(name,kind)
        assert note['role']==variant and note['source']==kind
        assert note['design']==reserve_fit.verify()
    elif variant=='chords':
        import chord_fit
        path = chord_fit.path(name,kind)
        assert note['role']=='guarded' and note['source']==kind
        assert note['design']==chord_fit.verify()
    else:
        assert read(visibility.SEAL)['design']==visibility.design()==note['design']
    assert sha(path)==note['glb']==checked['sha256']==data['glb']==sweep['glb']
    assert reference==checked['parent']
    assert sha(path.with_name('cage.npz'))==checked['cageHash']
    assert not any(c['lost'] for c in note['coverage'].values())
    assert sweep['passed'] and sweep['viewer']==sha(HERE/'viewer.js')
    assert sweep['checker']==sha(ROOT/'pipeline/swept.cpp')
    assert not any(o['unresolved'] for o in sweep['arcs'].values())
    assert checked['after']['clear'] and checked['safety']['ok']
    assert not note['published'] and not checked['published'] and not data['published']
    assert data['acceptance']==score.certify(data['views'])
    return path,data,checked,sweep


def run(name,kind,variant):
    file,data,_,_ = records(name,kind,variant)
    src = Source(name,kind)
    reference = HERE/name/(kind+'-peers.json')
    ref = read(reference)
    assert ref['settings']==policy(name,kind)
    assert sha(src.native/'registration.json')==data['evidence']
    assert sha(src.cal/'cameras.json')==data['calibration']
    assert data['limits']==read(HERE/'tolerances.json')['limits']
    geo = src.fixture.geometry(file)[0]
    output = dict(peers=sha(reference),settings=ref['settings'],limits=data['limits'],
                  glb=sha(file),views={})
    for key in order(kind):
        view = measurement(src.native,key,src.raw)
        code = codes(name,kind,key,ref)
        regions = score.windows(view,src.fixture,src.domain(key)[0])
        stats = data['views'][key]
        hit,_,z = view.render(*geo)
        row,fields = evaluate.evaluate(view,hit,z,stats['depth']['tolerance'],
                                       bands=score.band_spec(data['limits'],src.fixture.span))
        assert all(stats[k]==row[k] for k in BANDS)
        groups = summarize(view,code,regions,fields,stats)
        output['views'][key] = groups
        print(name,kind,variant,key,*[round(100*groups[k]['groups']['supported']['within'],2)
                                       for k in BANDS],flush=True)
    save(HERE/name/variant/(kind+'-peer-scores.json'),output)
    if kind=='direct':
        before,after = evaluate_close(name,file,folder=variant)
        print('Held',name,*[round(100*t['depth']['within'],3) for t in (before,after)])


if __name__=='__main__':
    visibility.seal()
    for task in sys.argv[1:]:
        run(*task.split('/'))
