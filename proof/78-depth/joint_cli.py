"""Audit an unlisted stock-recipe portrait with the optional joint fit."""
from common import HERE,ROOT,read,sha,np,save
from cli_check import check
from replay_adapter import match,compare_sources,inputs
from turnaround.support import Support
from turnaround.fields import measurement
from additional import records
from render import Source
from depth import evaluate
from clay import score


def run():
    log='joint-cli.txt'
    check('orla',log,'direct')
    ref=Source('orla','direct')
    expected,card,fit,sweep=records('orla','direct','mutual')
    s,=[line for line in (HERE/'checks'/log).read_text().splitlines() if line.startswith('Joint candidate ')]
    file,code=s.split(' candidate ',1)[1].split(' SHA256 ')
    path=ROOT/file
    result=match(path,expected)
    assert sha(path)==code==card['glb']==sweep['glb']
    report=read(path.with_name('report.json'))
    assert report['joint'] and report['parent']==sha(path.parent.parent/'checked/clay.glb')
    assert all(report[k]==fit[k] for k in ('used','steps','trials','safety'))
    candidate=read(path.with_name('score.json'))
    assert candidate['views']==card['views'] and candidate['acceptance']==card['acceptance']
    support=path.parent.parent/'support'
    assert candidate['support']['index']==sha(support/'index.json')
    compare_sources('orla','direct',Support(support,read(support/'index.json')))
    assert candidate['support']['views']==read(HERE/'orla/mutual/direct-peer-scores.json')['views']
    archive=path.parent/'evidence'
    index=read(archive/'index.json')
    assert index['glb']==code and tuple(index['views'])==tuple(card['views']) and not index['published']
    geo=ref.fixture.geometry(path)[0]
    valid=0
    for k,item in index['views'].items():
        for r in item.values():
            assert sha(archive/r['file'])==r['sha256']
        view=measurement(ref.native,k,ref.raw)
        hit,_,z=view.render(*geo)
        stats,fields=evaluate.evaluate(view,hit,z,card['views'][k]['depth']['tolerance'],
                                      bands=score.band_spec(card['limits'],ref.fixture.span))
        with np.load(archive/item['numeric']['file'],allow_pickle=False) as rec:
            np.testing.assert_array_equal(rec['renderedMm'],np.where(hit>=0,z,np.nan))
            np.testing.assert_array_equal(rec['sourceMm'],np.where(view.valid,view.z,np.nan))
            np.testing.assert_array_equal(rec['domain'],ref.domain(k)[0])
            np.testing.assert_array_equal(rec['signedMm'],rec['renderedMm']-rec['sourceMm'])
            for b,a in zip(('depth','local','fine'),('signedMm','localMm','fineMm'),strict=True):
                np.testing.assert_array_equal(rec[a],fields[b])
                assert stats[b]==card['views'][k][b]
        valid+=stats['depth']['valid']
        print(k,'checked',stats['depth']['valid'],'valid pixels and three error fields')
    result.update(valid=valid,programs=inputs(),design=read(HERE/'orla/mutual/direct.json')['design'],
                  command=sha(HERE/'checks'/log),checker=sha(HERE/'joint_cli.py'))
    save(HERE/'checks/joint-cli.json',result)
    print('Joint command confirmed',valid,'rays',code)


if __name__=='__main__':
    run()
