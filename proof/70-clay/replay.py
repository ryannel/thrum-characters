"""Build a research preview in an isolated offline project. Never publishes a cast."""
import argparse
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import monotonic

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CACHE=ROOT/'.cache/clay70'
TEMPLATES=('base.obj','recipe.json','targets','rig.mixamo.json','weights.mixamo.json','clothes')
INPUT=('frame','age','macro','athletic','pupilSpanMm')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    code=ROOT/'pipeline'
    return sorted(p for pattern in ('*.py','*.cpp','clay/*.py') for p in code.glob(pattern))


def fingerprint():
    def group(paths):
        entries={str(p.relative_to(ROOT)):digest(p) for p in paths}
        return sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()
    assets=[]
    for name in TEMPLATES:
        path=ROOT/'templates'/name
        if path.is_file():
            assets.append(path)
        else:
            assets.extend(f for f in path.rglob('*') if f.suffix in ('.gz','.target','.obj','.mhclo'))
    return dict(code=group(sources()),templates=group(assets),
                clay={p.name:digest(p) for p in sorted((ROOT/'pipeline/clay').glob('*.py'))},
                preparation=digest(HERE/'prepare.py'))


def isolate(folder,root):
    for p in sources():
        dest=root/p.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dest)
    for name in TEMPLATES:
        p=ROOT/'templates'/name
        dest=root/p.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.symlink_to(p)
    # Copy rather than link native helpers. A cold cache may compile privately.
    (root/'.cache').mkdir()
    for name in ['libraster.so','libswept.so']:
        p=ROOT/'.cache'/name
        if p.is_file():
            shutil.copy2(p,root/'.cache')
    # No held pixels, Studio directories, previous fits or published assets.
    source=json.loads((folder/'source.json').read_text())
    source['recipe']={k:source['recipe'][k] for k in INPUT}
    keep={k:source[k] for k in ('recipe','inputs','fit','jawConfidence')}
    (root/'input').mkdir()
    (root/'input/source.json').write_text(json.dumps(keep))
    shutil.copyfile(folder/'fit.npz',root/'input/fit.npz')
    return keep


def build(folder,root):
    isolate(folder,root)
    env={k:os.environ[k] for k in ('PATH','HOME','TMPDIR','LANG','LC_ALL') if k in os.environ}
    env.update(THRUM_OFFLINE='1',PYTHONPATH=str(root/'pipeline'),OPENBLAS_NUM_THREADS='1',
               MPLCONFIGDIR=str(root/'.cache/mpl'),PYTHONNOUSERSITE='1')
    start=monotonic()
    subprocess.run([sys.executable,'-m','clay.fit','input','out'],cwd=root,env=env,check=True)
    model=root/'out/clay.glb'
    stats=json.loads((root/'out/report.json').read_text())
    validate=root/'validation.json'
    subprocess.run(['node',str(ROOT/'scripts/validate.mjs'),'--out',str(validate),str(model)],
                   cwd=root,check=True)
    stats['validation'],=json.loads(validate.read_text()).values()
    if stats['sha256']!=digest(model):
        raise ValueError('Output digest differs')
    return model,stats,round(monotonic()-start,2)


def install(folder,dest,signature,repeat):
    started=[]
    with tempfile.TemporaryDirectory() as work:
        model,stats,seconds=build(folder,Path(work))
        started.append(seconds)
        if repeat:
            with tempfile.TemporaryDirectory() as second:
                again,check,seconds=build(folder,Path(second))
                started.append(seconds)
                if digest(model)!=digest(again) or stats!=check:
                    raise ValueError('Two independent runs differ')
                stats['repeatSha256']=digest(again)
        if fingerprint()!=signature:
            raise ValueError('Fitter or templates changed during replay')
        stats.update(code=signature['code'],templates=signature['templates'],seconds=started)
        dest.mkdir(exist_ok=True,parents=True)
        # Study-only paths. Switch the live version last.
        meta=dict(sha=stats['sha256'],label='Neutral fit · 52 joints',validation=stats['validation'])
        for name,value in [('clay.glb',None),('report.json',stats),('live.json',meta)]:
            staged=dest/(name+'.pending')
            if value is None:
                shutil.copyfile(model,staged)
            else:
                staged.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
            staged.replace(dest/name)
        print(dest,started,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',help='ID previously prepared by prepare.py')
    parser.add_argument('--dense',action='store_true')
    parser.add_argument('--preview',action='store_true',help='Install this study in the loopback viewer')
    parser.add_argument('--repeat',action='store_true',help='Require two identical fresh solves')
    parser.add_argument('--locked',action='store_true',help='Require the saved solver fingerprint')
    parser.add_argument('--control',action='store_true',help='Keep an alternate capture fit alongside the main one')
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',args.name):
        parser.error('Expected a local source identifier')
    tag=args.name+('-dense' if args.dense else '-sparse')
    signature=fingerprint()
    if args.locked and signature!=json.loads((HERE/'freeze.json').read_text()):
        raise ValueError('Solver or template mismatch against saved experiment')
    if args.preview and args.control:
        parser.error('Choose one destination')
    if args.preview and args.name not in ('orla','arun'):
        parser.error('Use the cache for subjects outside this comparison')
    dest=CACHE/(tag+'-result')
    if args.preview:
        dest=HERE/args.name
    elif args.control:
        dest=HERE/tag
    install(CACHE/tag,dest,signature,args.repeat)


if __name__=='__main__':
    main()
