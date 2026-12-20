"""Verify the frozen sources, real scorecards, native rays, rigs and delivery.
Default verifies numbers on disk without any services or rebuilds.
Pass --render to independently re-rasterize *every* archived clay surface.
"""
import argparse
from collections import Counter
import re
from urllib.parse import unquote
from common import HERE, ROOT, CACHE, BASE, read, sha, np
from compare import scheduled, score_file, check_export, surfaces, archive, BANDS
from experiment import SOURCES, FREEZE, CHECKED, variants
from fields import native
from data import paths
from inserts import lock
from turnaround.fields import measurement
from clay import score
from depth.rays import digest
from depth import evaluate
from PIL import Image

POST = ('crossings','fractional','membrane')


def rays(file,view,domain,record,geometry=None):
    assert file==HERE/record['archive']['file']
    assert sha(file)==record['archive']['sha256']
    with np.load(file,allow_pickle=False) as rec:
        assert np.array_equal(rec['R'],view.camera.R)
        assert np.array_equal(rec['offset'],view.camera.offset)
        assert float(rec['scale'])==view.camera.scale
        assert str(rec['sign'])=='positive = exported surface closer to camera'
        rendered = rec['renderedMm']
        assert digest(rendered)==record['renderedDigest']
        if geometry is not None:
            hit,_,z = view.render(*geometry)
            assert np.array_equal(rendered,np.where(hit>=0,z,np.nan),equal_nan=True)
        assert np.array_equal(rec['sourceMm'],np.where(view.valid,view.z,np.nan),equal_nan=True)
        signed = rendered-rec['sourceMm']
        assert np.array_equal(rec['signedMm'],signed,equal_nan=True)
        for k,field in zip(BANDS,('signedMm','localMm','fineMm')):
            error = rec[field]
            if k!='depth':
                assert not np.isfinite(error[~np.isfinite(signed)]).any()
            row = record[k]
            assert evaluate.summarize(error,view.valid,row['tolerance'])==row
        assert record['renderedOutsideInterior']==np.count_nonzero(~domain&np.isfinite(rendered))


def measurement_set(name,target,methods,counts,render):
    source = native(name,target)
    frozen = read(FREEZE)['design']['sources'][name][target]
    raw = read(source/'registration.json')
    cal = paths(name,target)[-1]
    fixture = score.Fixture.load(cal,read(cal/'cameras.json'))
    runs = {m:read(score_file(name,target,m)) for m in methods}
    geoms = {}
    for method,s in runs.items():
        path = check_export(name,method)
        assert s['glb']==sha(path) and not s['published']
        assert s['calibration']==frozen['calibration'] and s['evidence']==frozen['native']
        assert s['support']==frozen['support'] and s['design']==sha(FREEZE)
        assert s['views'].keys()==raw['views'].keys()
        assert s['limits']==read(HERE/'tolerances.json')['limits']
        assert s['acceptance']==score.certify(s['views'])
        counts['real_accepted'] += s['acceptance']['complete']
        counts['cards'] += 1
        if render and any(archive(name,target,method,k) for k in s['views']):
            geoms[method] = fixture.geometry(path)[0]
    for key,row in raw['views'].items():
        view = measurement(source,key,raw,normals=True)
        with np.load(source/(key+'.npz'),allow_pickle=False) as rec:
            domain = rec['domain']
        assert digest(domain)==row['source']
        assert domain.size==row['total']==row['background']+row['boundary']+row['interiorPixels']
        assert domain.sum()==row['interiorPixels']==row['depthValid']+row['depthUnavailable']
        assert view.valid.sum()==row['depthValid']
        assert row['normalValid']+row['normalUnavailable']==row['interiorPixels']
        windows = score.windows(view,fixture,domain)
        counts['cameras'] += 1
        for method,s in runs.items():
            r = s['views'][key]
            assert r['sourceMissing']==row['depthUnavailable']
            assert r['normalUnavailable']==row['normalUnavailable']
            assert r['fullExport']['valid']==row['depthValid']
            assert r['passed']==all(r[k]['passed'] for k in BANDS)
            assert r['accepted']==(r['passed'] and not r['sourceMissing'])
            for k in BANDS:
                v = r[k]
                assert v['valid']==row['depthValid']==v['covered']+v['missing']
                assert v['agreeing']<=v['covered'] and v['within']==v['agreeing']/v['valid']
                assert v['passed']==(v['agreeing']==v['valid'])
                assert v['coverage']==v['covered']/v['valid']
                assert v['tolerance']==fixture.span*s['limits'][k]['toleranceSpan']
                assert (v['p95'] is None)==(v['covered']<np.ceil(.95*v['valid']))
                assert r['allInterior'][k]['within']==v['agreeing']/domain.sum()
                groups = list(r['byEvidence'][k].values())
                for field in ('valid','agreeing','missing'):
                    assert sum(a.get(field,0) for a in groups)==v[field]
            assert r['regions'].keys()==windows.keys()
            for label,window in windows.items():
                region = r['regions'][label]
                if window is None:
                    assert region['interior']==0
                    continue
                origin,crop,mask = window
                assert region['origin']==list(origin) and region['mask']==digest(mask)
                assert region['sourceMissing']==np.count_nonzero(mask&~view.valid[crop])
                assert all(region[k]['valid']==region['interior']==mask.sum() for k in BANDS)
                counts['visible_regions'] += 1
            counts['camera_scores'] += 1
            assert ('archive' in r)==archive(name,target,method,key)
            if 'archive' in r:
                file = surfaces(name,target,method,key)
                rays(file,view,domain,r,geoms.get(method))
                counts['native_archives'] += 1
                counts['archived_bytes'] += file.stat().st_size
                counts['archived_valid'] += row['depthValid']
        print(name,target,key,len(methods),'methods',row['depthValid'],'valid',
              counts['native_archives'],'archives',flush=True)


def additional_rays(name,kind,counts,render):
    """Same main-view gate and original coverage at every supplemental step."""
    from band_views import records,MODELS,PREVIEWS
    from additional import records as pilot
    from native_peers import policy,codes
    from turnaround.support import assess
    from render import Source
    ref = Source(name,kind)
    variant = MODELS[kind]
    parent = read(score_file(name,kind,variant+CHECKED))
    runs = {k:records(name,variant,k) for k in PREVIEWS}
    if (name,kind)==('orla','saved'):
        runs['boundary'] = pilot(name,kind,'boundary')
    votes = read(HERE/name/(kind+'-peers.json'))
    assert votes['settings']==policy(name,kind)
    groups = read(HERE/name/(kind+'-peer-scores.json'))
    per = {k:read(HERE/name/k/(kind+'-peer-scores.json')) for k in runs if k not in ('balanced','bands')}
    geos = {}
    for k,(file,stat,fit,sweep) in runs.items():
        assert stat['glb']==sha(file)
        assert all(stat[j]==parent[j] for j in ('calibration','evidence','limits'))
        assert not stat['published'] and stat['acceptance']==score.certify(stat['views'])
        assert not stat['acceptance']['complete']
        assert set(stat['views'])==set(parent['views'])
        if render:
            geos[k] = ref.fixture.geometry(file)[0]
        counts['supplemental_cards'] += 1
    for key,base in parent['views'].items():
        view = measurement(ref.native,key,ref.raw)
        code = codes(name,kind,key,votes)
        assert np.array_equal(code!=255,view.valid)
        if render:
            with np.load(HERE/base['archive']['file'],allow_pickle=False) as rec:
                before = np.isfinite(rec['renderedMm'])
            regions = score.windows(view,ref.fixture,ref.domain(key)[0])
        for label,(file,stat,fit,sweep) in runs.items():
            row = stat['views'][key]
            assert row['depth']['covered']>=base['depth']['covered']
            assert all(row[b]['valid']==base[b]['valid'] and row[b]['tolerance']==base[b]['tolerance']
                       for b in BANDS)
            if render:
                hit,_,z = view.render(*geos[label])
                assert not np.any(view.valid & before & (hit<0))
                bands = score.band_spec(stat['limits'],ref.fixture.span)
                stats,fields = evaluate.evaluate(view,hit,z,row['depth']['tolerance'],bands=bands)
                assert all(stats[b]==row[b] for b in BANDS)
                if label!='bands':
                    old = (groups['views'][key]['coupled'] if label=='balanced' else per[label]['views'][key])
                    assert assess(code,fields,regions,row)==old
                    counts['peer_score_replays'] += 1
                counts['supplemental_rays'] += row['depth']['valid']
            counts['supplemental_scores'] += 1
    print(name,kind,'native support and',len(runs),'additional exports checked',flush=True)


def attribution(name,counts,render):
    """Re-score the eight isolated stage ablations on the original camera grids."""
    from stage_table import tests
    from stage import output,SWITCHES
    from render import Source
    ref = Source(name,'saved')
    controls = tests(name)
    geometry = {}
    for label in SWITCHES:
        path = output(ref,label)
        assert sha(path)==controls[label]['glb']
        if render:
            geometry[label] = ref.fixture.geometry(path)
    limits = read(HERE/'tolerances.json')['limits']
    for key in controls['ten']['views']:
        if render:
            view = measurement(ref.native,key,ref.raw,normals=True)
            domain = ref.domain(key)[0]
            windows = score.windows(view,ref.fixture,domain)
        for label in SWITCHES:
            row = controls[label]['views'][key]
            if render:
                report,fields,h,z = score.measure(view,geometry[label],domain,windows,limits,ref.fixture.span)
                report['renderedDigest'] = digest(np.where(h>=0,z,np.nan))
                assert report==row
                counts['isolated_stage_rays'] += row['depth']['valid']
                del fields,h,z
            counts['isolated_stage_scores'] += 1
    print(name,len(SWITCHES),'first-stage ablations checked',flush=True)


def confidence(name,kind,counts,render):
    """Recheck the original denominator and the two unused portrait cameras."""
    from confidence_fit import location,manifest
    from render import Source
    file = location(name,kind).with_name('checked')/'clay.glb'
    row = read(HERE/name/'conflicts'/(kind+'-scores.json'))
    assert row['glb']==sha(file) and row['fit']==sha(manifest(name,kind))
    assert row['program']==sha(HERE/'confidence_eval.py') and not row['published']
    assert row['acceptance']==score.certify(row['views'])
    limits=read(HERE/'tolerances.json')['limits']
    def check(ref,records):
        geom=ref.fixture.geometry(file) if render else None
        for key,expected in records.items():
            assert expected['depth']['valid']==ref.raw['views'][key]['depthValid']
            if render:
                v=measurement(ref.native,key,ref.raw,normals=True)
                domain=ref.domain(key)[0]
                rois=score.windows(v,ref.fixture,domain)
                actual,fields,h,z=score.measure(v,geom,domain,rois,limits,ref.fixture.span)
                actual['renderedDigest']=digest(np.where(h>=0,z,np.nan))
                assert expected==actual
                counts['confidence_rays']+=expected['depth']['valid']
                del fields,h,z
            counts['confidence_scores']+=1
    source=Source(name,kind)
    assert set(row['views'])==set(source.raw['views'])
    check(source,row['views'])
    if kind=='direct':
        check(Source(name,'saved'),dict(front=row['unusedPortrait']))


def additional_trials(name,kind,counts,render):
    """Recreate all measured and held camera records on stored experimental GLBs."""
    from render import Source
    from isolated import location
    limits=read(HERE/'tolerances.json')['limits']
    source=Source(name,kind)
    held=Source(name,'saved') if kind=='direct' else None
    for mode in POST:
        note=HERE/name/mode/(kind+'.json')
        row=read(note.with_name(kind+'-scores.json'))
        path=location(name,kind,mode).with_name('checked')/'clay.glb'
        assert row['fit']==sha(note) and row['glb']==sha(path) and not row['published']
        assert row['limits']==limits and row['acceptance']==score.certify(row['views'])
        assert set(row['views'])==set(source.raw['views'])
        def verify_views(s,data):
            geom=s.fixture.geometry(path) if render else None
            for key,expected in data.items():
                assert expected['depth']['valid']==s.raw['views'][key]['depthValid']
                if render:
                    view=measurement(s.native,key,s.raw,normals=True)
                    domain=s.domain(key)[0]
                    rois=score.windows(view,s.fixture,domain)
                    actual,fields,h,z=score.measure(view,geom,domain,rois,limits,s.fixture.span)
                    actual['renderedDigest']=digest(np.where(h>=0,z,np.nan))
                    assert expected==actual
                    counts['post_rays']+=expected['depth']['valid']
                    del fields,h,z
                counts['post_scores']+=1
        verify_views(source,row['views'])
        if held:
            assert row['held'].keys()=={'front'}
            verify_views(held,row['held'])
        print(name,kind,mode,'camera checks passed',flush=True)


def rigs(name,counts):
    from band_views import MODELS,PREVIEWS,records
    tested = read(HERE/name/'viewer.json')
    assert tested['previous']['clay']==sha(BASE/name/'clay.glb')
    assert len(tested['poses'])==11 and len(tested['modes'])==6
    for target,frames in tested['frames'].items():
        assert frames.keys()==read(HERE/name/(target+'-fields.json'))['views'].keys()
        assert max(v['ndcMaxError'] for v in frames.values())<1.e-12
        counts['browser_projections'] += len(frames)
    expected = ['legacy','disabled',*variants(name),*[k+CHECKED for k in variants(name)]]
    supplemental = {method+'-'+trial:records(name,method,trial)
                    for method in MODELS.values() for trial in PREVIEWS}
    assert set(tested['models'])==set(expected)|set(supplemental)
    checks = []
    for label,(file,report,fit,sweep) in supplemental.items():
        assert tested['models'][label]==sha(file)
        assert report['published'] is False
        checks.append((file,fit,sweep))
        counts['extra_models'] += 1
    for m in expected:
        path = check_export(name,m)
        assert tested['models'][m]==sha(path)
        counts['browser_models'] += 1
        if not m.endswith(CHECKED):
            continue
        fit = read(HERE/name/'fits'/(m+'.json'))['fit']
        sweep = read(HERE/name/'sweeps'/(m+'.json'))
        checks.append((path,fit,sweep))
    from cells import storage,meta
    from confidence_fit import location,manifest
    for kind in ('saved','direct'):
        index=HERE/name/(kind+'-cells.json')
        decision=read(index)
        assert decision['code']==meta()['code'] and decision['program']==sha(HERE/'cells.py')
        assert decision['source']==sha(native(name,kind)/'registration.json')
        for key,item in decision['views'].items():
            assert item['archive']==sha(storage(name,kind,key))
            counts['outline_valid']+=item['valid']
            counts['outline_views']+=1
        obj=read(manifest(name,kind))
        assert obj['code']==sha(HERE/'confidence_fit.py') and obj['evidence']==sha(index)
        assert obj['protocol']==sha(HERE/'confidence-protocol.md') and not obj['published']
        path=location(name,kind)
        assert obj['checked']['parent']==obj['fit']['sha256']==sha(path)
        checks.append((path.with_name('checked')/'clay.glb',obj['checked'],obj['sweep']))
        counts['confidence_models']+=1
        from isolated import location as later_file
        for mode in POST:
            manifest_path=HERE/name/mode/(kind+'.json')
            extra=read(manifest_path)
            assert extra['design']==sha(FREEZE) and not extra['published']
            if mode=='crossings':
                assert extra['program']==sha(HERE/'crossing_fit.py')
                assert extra['detector']==sha(HERE/'crossings.py')
                assert extra['rows']==sha(HERE/'crossing_terms.py')
            else:
                assert extra['program']==sha(HERE/'isolated.py')
                assert all(sha(ROOT/k)==v for k,v in extra['dependencies'].items())
            expected='ten-checked' if kind=='saved' else 'direct-checked'
            assert extra['parent']==sha(check_export(name,extra.get('method',expected)))
            path=later_file(name,kind,mode)
            assert extra['checked']['parent']==extra['fit']['sha256']==sha(path)
            checks.append((path.with_name('checked')/'clay.glb',extra['checked'],extra['sweep']))
            counts['post_models']+=1
    for method in ('four','ten'):
        folder = HERE/name/'section-response'
        control = read(folder/(method+'-checked.json'))
        assert control['inputs']==sha(folder/(method+'.json'))
        assert control['base']==sha(check_export(name,method+'-checked'))
        for sign in ('minus','plus'):
            row = control[sign]
            path = CACHE/name/'section-response'/method/sign/'checked/clay.glb'
            assert row['fit']['sha256']==sha(path)
            assert row['fit']['parent']==sha(path.parent.parent/'clay.glb')
            checks.append((path,row['fit'],row['sweep']))
            counts['checked_strip_models'] += 1
    for path,fit,sweep in checks:
        assert sweep['glb']==sha(path) and sweep['passed']
        assert sweep['checker']==sha(ROOT/'pipeline/swept.cpp') and sweep['viewer']==sha(HERE/'viewer.js')
        assert not sweep['skinStaticContacts'] and not sweep['eyeStaticContacts']
        assert len(sweep['arcs'])==5
        for r in sweep['arcs'].values():
            assert not r['unresolved'] and r['areaLower']>0
            counts['swept_arcs'] += 1
            counts['swept_chords'] += r['chords']
        assert len(fit['rig']['poses'])==11 and fit['rig']['joints']==52 and fit['rig']['components']==1
        assert fit['after']['clear'] and len(fit['after']['poses'])==11
        for pose in fit['after']['poses'].values():
            assert all(p['lowerBoundMm']>0 and not p['intersections'] and not p['verticesInside'] for p in pose)
            counts['rig_poses'] += 1
        assert all(not a['satelliteMm2'] for a in fit['after']['optical'])


def delivery(counts,links=True):
    files = set()
    for path in sorted((HERE/'checks').glob('glb*.json')):
        for k,r in read(path).items():
            assert (ROOT/k).is_file() and not r['numErrors'] and not r['numWarnings']
            files.add(k)
    counts['gltf_files'] = len(files)
    assert read(HERE/'checks/validated-exports.json')=={k:sha(ROOT/k) for k in files}
    for p in HERE.rglob('*.jpg'):
        with Image.open(p) as im:
            im.verify()
        counts['plates'] += 1
    if links:
        for path in HERE.rglob('*.md'):
            for ref in re.findall(r'\]\(([^)]*)\)',path.read_text()):
                file = unquote(ref.partition('#')[0])
                if file and '://' not in file:
                    assert (path.parent/file).exists(),(path,file)
                    counts['local_links'] += 1


def ledger(counts):
    log = read(HERE/'attempts.json')
    assert not log['billingChanges'] and not log['unknownCharges']
    assert log['currentCount']==len(log['attempts'][HERE.name])<=log['studyAttemptLimit']
    counts['new_submissions'] = log['currentCount']
    counts['previous_submissions'] = log['priorCount']
    observed = {}
    for item in log['attempts'][HERE.name]:
        folder,role = ROOT/item['folder'],item['role']
        assert read(folder/(role+'-submission.json'))==item['submission']
        assert read(folder/(role+'-outcome.json'))==item['result']
        assert sha(folder/(role+'.json'))==item['receiptHash']
        assert len(item['submission']['inputs'])==1
        observed[folder/(role+'-submission.json')] = item
        if role=='sheet' and read(folder/'review.json')['blocked']:
            counts['rejected_colour'] += 1
            assert not (folder/'depth-submission.json').exists()
            assert not (folder/'normal-submission.json').exists()
    assert set((CACHE/'captures').rglob('*-submission.json'))==set(observed)
    for name in SOURCES:
        atlas = ROOT/read(BASE/name/'source.json')['atlas']
        assert read(HERE/name/'packed.json')['outlineOnly']==(atlas/'geometry-only.json').is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render',action='store_true')
    parser.add_argument('--delivery',action='store_true',help='Only verify deliveries, rigs, links and provenance')
    parser.add_argument('--no-links',action='store_true',help='Skip checking Markdown links while drafting')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Assertions required')
    lock()
    totals = Counter()
    ledger(totals)
    for name in SOURCES:
        rigs(name,totals)
    delivery(totals,links=not args.no_links)
    print('Delivery',dict(totals),flush=True)
    if not args.delivery:
        for name in SOURCES:
            for target,methods in scheduled(name).items():
                all_methods = [*methods,*scheduled(name,checked=True)[target]]
                measurement_set(name,target,all_methods,totals,args.render)
            for kind in ('saved','direct'):
                additional_rays(name,kind,totals,args.render)
            attribution(name,totals,args.render)
            for kind in ('saved','direct'):
                confidence(name,kind,totals,args.render)
                additional_trials(name,kind,totals,args.render)
    print('Verified',dict(totals),'rendered again',args.render and not args.delivery,flush=True)


if __name__=='__main__':
    main()
