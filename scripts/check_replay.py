"""Verify published photographic builds and compare two independent replays.

Run after each batch, before replacing the outputs. Keep the first JSON
outside generated directories. Blender project bytes and optional preview
renders are reported separately because the second run may use --no-blend.
"""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from capture_set import digest,roster
from review import fingerprint
from workflow import candidate,read,write


def snapshot(root,name):
    folder=root/'exports'/name
    public=root/'web/public/characters'/name
    original=read(folder/'published.json')
    # Reuse the publication gate, including every beard and groom check.
    proof=candidate(root,name,True)
    if original!=proof:raise ValueError(f'{name} does not match the published build')
    if fingerprint(root/'sources'/name)[0]!=proof['inputs']:
        raise ValueError(f'{name} inputs changed after publication')
    asset=read(public/'asset.json')
    author=dict(proof['authoring'])
    files={}
    if 'hair' in proof:
        hair=read(folder/'hair/hair.json')
        for file,sha in hair['files'].items():
            (author if file in ('hair.blend','portrait.png') else files)['hair/'+file]=sha
    renderer={p.name:digest(p) for p in sorted((root/'web').glob('*.js'))}
    return dict(subject=name,inputs=proof['inputs'],models=proof['models'],renderer=renderer,
                surfaces=proof['surfaces'],viewer=asset['resources'],
                metadata=digest(public/'asset.json'),controls=proof['channels'],
                grooming=files,hair=proof.get('hair'),beard=proof.get('beard'),
                appearance=read(folder/'review/review.json')['appearance'],
                authoring=author)


def changed(a,b,path=''):
    """Name changed paths explicitly, including removed or newly added data."""
    if isinstance(a,dict) and isinstance(b,dict):
        for key in sorted(a.keys()|b.keys()):
            suffix=path+'.'+key if path else key
            if key not in a or key not in b:yield suffix
            else:yield from changed(a[key],b[key],suffix)
    elif a!=b:yield path


def comparison(older,current):
    if older.get('format')!=1 or older.get('format')!=current['format']:
        raise ValueError('Different replay format')
    before,after=older['subjects'],current['subjects']
    if not before or before.keys()!=after.keys():raise ValueError('Different roster')
    result={}
    for name in after:
        a,b=before[name],after[name]
        if a['subject']!=name or b['subject']!=name:raise ValueError('Different subject')
        if a['inputs']!=b['inputs']:raise ValueError(f'{name} capture inputs differ')
        changes=list(changed(a,b))
        result[name]=dict(differences=[k for k in changes if not k.startswith('authoring.')],
                          authoring=[k for k in changes if k.startswith('authoring.')])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--against',type=Path)
    opt=p.parse_args()
    if opt.against and opt.out.resolve()==opt.against.resolve():p.error('Keep the earlier snapshot')
    rows={}
    for name in roster(opt.names):
        row=rows[name]=snapshot(opt.root.resolve(),name)
        print(name,row['models']['lod0.glb'],len(row['viewer']),'resources',flush=True)
    record=dict(format=1,subjects=rows)
    if opt.against:
        delta=comparison(read(opt.against),record)
        record.update(against=digest(opt.against),comparison=delta)
        for key,result in delta.items():print(key,result)
    write(opt.out,record)
    if opt.against and any(row['differences'] for row in delta.values()):
        raise SystemExit('Replayed outputs differ. Inspect the comparison.')
