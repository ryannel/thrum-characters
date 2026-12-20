"""Exercise ray_bounds on each orthogonal pair and verify both private exports."""
import sys
from common import HERE,sha,np,save,read
import ray_bounds as rb
from render import Source
from band_views import MODELS,records
from turnaround.fields import measurement
from depth.rays import digest
from depth.evaluate import patches,summarize
from clay.score import windows


def describe(section,bounds,selection,model_codes,origin):
    gap = bounds[section]
    measured = selection&np.isfinite(gap)
    conflict = selection&(gap>0)
    tested = int(measured.sum())
    n = int(conflict.sum())
    block = dict(valid=int(selection.sum()),tested=tested,unknown=int(selection.sum())-tested,
                 challenged=n,models={})
    if n:
        values = gap[conflict]
        block.update(minMm=values.min(),medianMm=np.median(values),maxMm=values.max())
    for method,code in model_codes.items():
        stats = rb.counts(code[section][conflict])
        assert sum(stats.values())==n
        block['models'][method] = stats
    if n:
        largest = patches(conflict)
        largest['box'][:2] = [a+b for a,b in zip(largest['box'][:2],origin,strict=True)]
        block['patches'] = largest
    return block


def explain(source,target,limit,excess,roi):
    """Use the smallest positive gap, not the most dramatic."""
    (x,y),crop,mask = roi
    gaps = excess[crop]
    ok = mask&(gaps>0)
    if not ok.any():
        return None
    r,c = np.unravel_index(np.argmin(np.where(ok,gaps,np.inf)),mask.shape)
    result = rb.witness(source,target,limit,x+c,y+r)
    assert abs(result['gapMm']-gaps[r,c])<1e-8
    return result


def compare(source,target,limit,rois,images):
    M,b,r = rb.transform(source,target,limit)
    excess = rb.bound(source,target,limit)
    codes = {label:rb.allocate(source,target,limit,excess,bank[source.name],bank[target.name])
             for label,bank in images.items()}
    row = dict(transform=M,offset=b,radius=r,
               all=describe(np.s_[:,:],excess,source.valid,codes,(0,0)),
               challenged=digest(excess>0),known=digest(np.isfinite(excess)),
               regions={},witness={})
    for k,data in rois.items():
        if data is None:
            continue
        origin,crop,selection = data
        sample = selection&source.valid[crop]
        summary = describe(crop,excess,sample,codes,origin)
        summary['mask'] = digest(selection)
        row['regions'][k] = summary
        if k in ('bridge','tip','wings','nostrils','lips','earA','earB','crown','jaw') and summary['challenged']:
            row['witness'][k] = explain(source,target,limit,excess,data)
            assert np.isclose(summary['minMm'],row['witness'][k]['gapMm'],atol=1.e-8)
    return row


def verify(name,kind):
    src = Source(name,kind)
    method = MODELS[kind]
    checked = method+'-checked'
    path,report,_,_ = records(name,method,'chords')
    geo = src.fixture.geometry(path)[0]
    limit = report['limits']['depth']['toleranceSpan']*src.fixture.span
    assert sha(src.native/'registration.json')==report['evidence']
    assert sha(src.cal/'cameras.json')==report['calibration']
    assert read(HERE/'tolerances.json')['limits']==report['limits']
    # The close portrait is an additional front check only in the saved cohort.
    axes = [(src.front,'rear')+(('front',) if src.close else ()),('left','right')]
    views,regions = {},{}
    images = dict(checked={},directional={})
    for key in sum(axes,()):
        view = views[key] = measurement(src.native,key,src.raw)
        regions[key] = windows(view,src.fixture,src.domain(key)[0])
        base = src.report(checked,key)
        row = report['views'][key]
        assert limit==base['depth']['tolerance']==row['depth']['tolerance']
        images['checked'][key] = src.values(key,checked,'renderedMm')
        hit,_,z = view.render(*geo)
        images['directional'][key] = np.where(hit>=0,z,np.nan)
        for k,r in zip(images,[base,row],strict=True):
            actual = images[k][key]
            if k=='checked':
                assert digest(actual)==r['renderedDigest']
            else:
                error = np.where(view.valid,actual-view.z,np.nan)
                assert summarize(error,view.valid,limit)==r['depth']
            present = view.valid&np.isfinite(actual)
            within = present&(abs(actual-view.z)<=limit)
            assert present.sum()==r['depth']['covered'] and within.sum()==r['depth']['agreeing']
            for feature,data in regions[key].items():
                if data:
                    assert digest(data[2])==r['regions'][feature]['mask']
    study = dict(person=name,source=kind,calibration=report['calibration'],evidence=report['evidence'],
                 toleranceMm=limit,models=dict(checked=src.reports[checked]['glb'],directional=report['glb']),
                 pairs={},cameras={k:v.camera.record() for k,v in views.items()})
    for side,keys in enumerate(axes):
        for key in keys:
            pairs = study['pairs'][key] = {}
            for peer in axes[1-side]:
                row = pairs[peer] = compare(views[key],views[peer],limit,regions[key],images)
                print(name,kind,key,'to',peer,
                      *[row['all'][k] for k in ('tested','challenged','unknown')],
                      'joint',*[v['bothFit'] for v in row['all']['models'].values()],flush=True)
                if peer==src.front:
                    for region in ('bridge','tip','wings','nostrils'):
                        v = row['regions'].get(region)
                        if v is not None:
                            print('   ',region,v['challenged'],'of',v['valid'],
                                  'min/med',*[round(v.get(k,0),3) for k in ('minMm','medianMm')])
    save(HERE/name/(kind+'-bounds.json'),study)


if __name__=='__main__':
    for job in sys.argv[1:]:
        verify(*job.split('/'))
