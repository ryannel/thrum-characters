"""Assess native consensus regions without ever dropping a primary ray."""
from common import HERE,read,sha,np,save
from native_peers import policy,codes,CATEGORIES
from report import order
from render import Source
from compare import score_file,check_export,surfaces,BANDS
from band_views import records,MODELS
from turnaround.fields import measurement
from clay import score
from depth import evaluate
from depth.rays import digest
import sys


def load_archive(name,kind,method,key,row,view):
    path = surfaces(name,kind,method,key)
    assert sha(path)==row['archive']['sha256']
    with np.load(path,allow_pickle=False) as rec:
        assert np.array_equal(rec['sourceMm'],np.where(view.valid,view.z,np.nan),equal_nan=True)
        assert digest(rec['renderedMm'])==row['renderedDigest']
        return {k:rec[f] for k,f in zip(BANDS,('signedMm','localMm','fineMm'),strict=True)}


def summarize(view,mask,regions,fields,stats):
    report = {}
    supported = mask==1
    assert np.array_equal(mask!=255,view.valid)
    for k,data in fields.items():
        limit = stats[k]['tolerance']
        grouped = {s:evaluate.summarize(data,mask==i,limit,components=i==1)
                   for i,s in enumerate(CATEGORIES)}
        for field in ('valid','agreeing','covered'):
            assert sum(a.get(field,0) for a in grouped.values())==stats[k][field]
        patch = {}
        for role,window in regions.items():
            if window is None:
                continue
            origin,crop,selection = window
            chosen = selection & supported[crop]
            assert selected_matches(origin,selection,stats['regions'][role])
            if chosen.any():
                patch[role] = evaluate.summarize(data[crop],chosen,limit,components=False)
        report[k] = dict(groups=grouped,supportedRegions=patch)
    return report


def selected_matches(origin,selection,summary):
    return (summary['mask']==digest(selection) and list(origin)==summary['origin']
            and int(selection.sum())==summary['interior'])


def trial(name,kind):
    src = Source(name,kind)
    reference = HERE/name/(kind+'-peers.json')
    ref = read(reference)
    assert ref['settings']==policy(name,kind)
    label = MODELS[kind]
    packed = (['legacy','four'] if kind=='saved' else ['directFour'])+[label+'-checked']
    file,updated,fit,sweep = records(name,label,'balanced')
    full = src.fixture.geometry(file)[0]
    prior = {m:read(score_file(name,kind,m)) for m in packed}
    for key,s in prior.items():
        assert s['glb']==sha(check_export(name,key))
        for field in ('calibration','evidence','limits'):
            assert s[field]==updated[field]
    output = dict(peers=sha(reference),settings=ref['settings'],limits=updated['limits'],
                  candidates={k:v['glb'] for k,v in {**prior,'coupled':updated}.items()},views={})
    for key in order(kind):
        view = measurement(src.native,key,src.raw)
        code = codes(name,kind,key,ref)
        regions = score.windows(view,src.fixture,src.domain(key)[0])
        rows = output['views'][key] = {}
        for method,s in prior.items():
            item = s['views'][key]
            fields = load_archive(name,kind,method,key,item,view)
            rows[method] = summarize(view,code,regions,fields,item)
            del fields
        item = updated['views'][key]
        hit,_,z = view.render(*full)
        stats,fields = evaluate.evaluate(view,hit,z,item['depth']['tolerance'],
                                         bands=score.band_spec(updated['limits'],src.fixture.span))
        assert all(item[b]==stats[b] for b in BANDS)
        rows['coupled'] = summarize(view,code,regions,fields,item)
        del fields
        print(name,kind,key,int((code==1).sum()),
              *[round(100*r['depth']['groups']['supported'].get('within',0.),2) for r in rows.values()],flush=True)
    save(HERE/name/(kind+'-peer-scores.json'),output)


if __name__=='__main__':
    for job in sys.argv[1:]:
        trial(*job.split('/'))
