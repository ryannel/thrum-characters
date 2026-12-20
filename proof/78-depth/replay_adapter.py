"""Verify the standalone solver against the independent experimental runs.

The two earlier study designs still measure their historical implementations.
This test calls the ordinary adapter without substituting any modules or rows.
"""
from pathlib import Path
import argparse
from common import HERE,ROOT,CACHE,read,sha,np,save
from cli_check import check,compare_export
from band_views import records,MODELS
from compare import check_export
from clay import balance
from render import Source
from turnaround.support import Support,prepare
from depth.rays import digest
from native_peers import source as vote_dir
from revisions import original


def inputs():
    files = ['pipeline/clay/balance.py','pipeline/turnaround/support.py',
             'pipeline/turnaround/workflow.py','pipeline/turnaround/diagnostic.py',
             'proof/78-depth/revisions/__init__.py','proof/78-depth/visibility.py',
             'proof/78-depth/paired_balance.py','proof/78-depth/replay_adapter.py',
             'pipeline/depth/chords.py','proof/78-depth/chord_fit.py']
    return dict(original={k:sha(original(ROOT/k)) for k in files if original(ROOT/k)!=ROOT/k},
        change={k:sha(ROOT/k) for k in files},
        historical=[sha(HERE/k) for k in ('frozen.json','balance-design.json','visibility-design.json',
                                            'chords-design.json')])


def compare_sources(name,kind,votes):
    old = read(HERE/name/(kind+'-peers.json'))
    assert set(votes.manifest['peers'])==set(old['peers'])
    assert votes.manifest['tolerance']==old['settings']['tolerance']
    for k,item in votes.manifest['views'].items():
        prior = old['views'][k]
        assert item['code']==prior['code'] and item['pairs']==prior['votes']
        assert item['groups']==prior['groups']
        fields = votes.load(k)
        with np.load(vote_dir(name,kind)/(k+'.npz'),allow_pickle=False) as data:
            for tag in ('yes','no','code'):
                assert digest(fields[tag])==digest(data[tag])
    print('All native support matches',name,kind,len(old['views']),'cameras',flush=True)


def match(path,expected):
    print(path.relative_to(ROOT),'vs',expected.relative_to(ROOT),flush=True)
    label = compare_export(path,expected)
    record = read(path.with_name('report.json'))
    assert record['sha256']==sha(path) and record['published'] is False
    assert record['after']['clear'] and record['safety']['ok']
    print(label,record['sha256'],flush=True)
    return dict(relative=str(path.relative_to(ROOT)),comparison=label,glb=sha(path),reference=sha(expected))


def applied(name,kind):
    src = Source(name,kind)
    path = CACHE/name/'adapter'/kind
    limits = read(HERE/'tolerances.json')['limits']
    votes = prepare(src.native,src.raw,path/'support',limits,src.fixture.span,10)
    compare_sources(name,kind,votes)
    target = path/'clay.glb'
    reference = check_export(name,MODELS[kind]+'-checked')
    note = balance.fit(src.path,src.cal,src.native,reference,target,limits,support=votes)
    assert note['support']==sha(votes.folder/'index.json')
    expected = records(name,MODELS[kind],'visibility')[0]
    result = dict(visibility=match(target,expected))
    target = path/'relief/clay.glb'
    note = balance.fit(src.path,src.cal,src.native,reference,target,limits,directional=True)
    assert note['directional'] and 'support' not in note
    expected = records(name,MODELS[kind],'chords')[0]
    original_rows = read(HERE/name/'chords'/(kind+'.json'))['terms']
    assert [r['system']['directional'] for r in note['steps']]==original_rows
    result['relief'] = match(target,expected)
    return result


def paths(log):
    for line in (HERE/'checks'/log).read_text().splitlines():
        if line.startswith(('Private candidate ','Checked candidate ','Coupled candidate ',
                            'Visibility candidate ','Relief candidate ')):
            token,r = line.split(' candidate ',1)
            p,tag = r.split(' SHA256 ')
            path = ROOT/p
            assert sha(path)==tag
            yield token,path


def standalone(log='standalone.txt'):
    name,kind = 'orla','direct'
    folder = HERE/name
    check(name,log,kind)
    targets = dict(paths(log))
    models = dict(Checked='direct-checked',Coupled='balanced',Visibility='visibility')
    if log=='directional.txt':
        models['Relief'] = 'chords'
    assert set(targets)=={'Private',*models}
    vote_folder = targets['Checked'].parent.parent/'support'
    votes = Support(vote_folder,read(vote_folder/'index.json'))
    compare_sources(name,kind,votes)
    output = {}
    for mode,variant in models.items():
        file = targets[mode]
        candidate = read(file.with_name('score.json'))
        assert candidate['support']['index']==sha(vote_folder/'index.json')
        if mode=='Checked':
            expected = check_export(name,variant)
        else:
            expected,stats,_,_ = records(name,kind,variant)
            assert stats['views']==candidate['views']
        output[variant] = match(file,expected)
        if mode in ('Visibility','Relief'):
            sections = read(folder/variant/'direct-peer-scores.json')['views']
            if mode=='Relief':
                history = read(file.with_name('report.json'))['steps']
                assert [r['system']['directional'] for r in history]==read(folder/variant/'direct.json')['terms']
        else:
            tag = 'coupled' if mode=='Coupled' else variant
            sections = {k:r[tag] for k,r in read(folder/'direct-peer-scores.json')['views'].items()}
        assert candidate['support']['views']==sections
        archive = file.parent/'evidence'
        index = read(archive/'index.json')
        assert index['glb']==sha(file) and set(index['views'])==set(sections)
        for k,r in index['views'].items():
            for asset in r.values():
                assert sha(archive/asset['file'])==asset['sha256']
        print('Matching scores, groups and regional measurements',mode,len(sections),'intact archives',flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks',nargs='*')
    args = parser.parse_args()
    baseline = inputs()
    for task in args.tasks:
        if task in ('standalone','directional'):
            marker = standalone(task+'.txt')
            dest = HERE/'checks'/(task+'.json')
        else:
            name,kind = task.split('/')
            marker = applied(name,kind)
            dest = HERE/name/'visibility'/(kind+'-adapter.json')
        assert baseline==inputs()
        save(dest,dict(programs=baseline,verified=marker))


if __name__=='__main__':
    main()
