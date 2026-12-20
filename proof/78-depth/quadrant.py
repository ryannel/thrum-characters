"""A new stock name, four inputs, ten independent scores and four witnesses."""
from pathlib import Path
from common import HERE,ROOT,read,sha,np
from cli_check import compare_export
from compare import score_file,check_export
from clay.registration import MAIN
from render import Source,SUFFIX
from turnaround.fields import measurement
from turnaround.support import Support
from depth import evaluate
from clay import score


def run():
    s = Source('orla','direct')
    lines = (HERE/'checks/quadrant.txt').read_text().splitlines()
    def locate(name):
        prefix = name+' candidate '
        rest, = [r.removeprefix(prefix) for r in lines if r.startswith(prefix)]
        file,ident = rest.split(' SHA256 ')
        path = ROOT/Path(file)
        assert sha(path)==ident
        return path
    raw,checked = locate('Private'),locate('Checked')
    assert raw.parent.name=='4' and checked.parent.parent==raw.parent
    assert set(read(raw.with_name('report.json'))['views'])==set(MAIN)
    for file,method in ((raw,'directFour'),(checked,'directFour-checked')):
        saved = check_export('orla',method)
        baseline = read(score_file('orla','direct',method))
        result = read(file.with_name('score.json'))
        assert result['glb']==sha(file) and not result['published']
        assert baseline['glb']==sha(saved)
        assert result['views'].keys()==baseline['views'].keys() and len(result['views'])==10
        assert baseline['acceptance']==result['acceptance']
        for k,r in result['views'].items():
            assert all(baseline['views'][k][section]==value for section,value in r.items())
        print(method,compare_export(file,saved),sha(file),'10 identical camera scores')
    evidence = checked.parent/'evidence'
    index = read(evidence/'index.json')
    assert index['glb']==sha(checked) and not index['published']
    dest = raw.parent/'support'
    support = Support(dest,read(dest/'index.json'))
    assert result['support']['index']==sha(dest/'index.json')
    assert tuple(support.manifest['peers'])==MAIN
    assert set(index['views'])==set(s.views)
    geom = s.fixture.geometry(checked)[0]
    for k,item in index['views'].items():
        assert all(sha(evidence/v['file'])==v['sha256'] for v in item.values())
        view = measurement(s.native,k,s.raw)
        domain,valid,z = s.domain(k)
        assert np.array_equal(valid,view.valid)
        h,_,d = view.render(*geom)
        r = result['views'][k]
        stats,fields = evaluate.evaluate(view,h,d,r['depth']['tolerance'],
                        bands=score.band_spec(result['limits'],s.fixture.span))
        assert all(stats[b]==r[b] for b in fields)
        with np.load(evidence/item['numeric']['file'],allow_pickle=False) as rec:
            cam = view.camera
            for key,actual in dict(renderedMm=np.where(h>=0,d,np.nan),sourceMm=np.where(valid,z,np.nan),
                    domain=domain,R=cam.R,scale=cam.scale,offset=cam.offset,
                    **{SUFFIX[j]:f for j,f in fields.items()}).items():
                np.testing.assert_array_equal(rec[key],actual)
        row = support.manifest['views'][k]
        assert set(row['pairs'])<=set(MAIN)
        assert result['support']['views'][k]==support.measure(view,fields,
                        score.windows(view,s.fixture,domain),r)
        print(k,int(valid.sum()),'unchanged native pixels, rendered ranges, three errors and voting subset')
    print('Only',support.manifest['peers'],'voted. All 10 were measured.')


if __name__=='__main__':
    run()
