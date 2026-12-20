"""One analysis plan, frozen observations, independent fittings and GLB read-back."""
import argparse
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import HERE, ROOT, CACHE, BASE, read, save, sha, np
from data import paths
from fields import native
from trace import surface, profile
from clay import depth_fit, registration
from clay.rig import Surface
from clay.verify import Rig
from turnaround.workflow import PRECISION

FREEZE = HERE/'frozen.json'
CORE = ('off','four','ring','poles','ten')
CHECKED = '-checked'
COUNT = dict(off=10,four=4,ring=8,poles=6,ten=10,directFour=4,directOff=10)
SOURCES = {k:['saved','alternative','solo','direct'] for k in read(HERE/'cases.json')}
SOURCES['orla'] += ['same','repeat']


def variants(name):
    return [*CORE,*SOURCES[name][1:],'directFour','directOff']


def cohort(method):
    method = method.removesuffix(CHECKED)
    if method in ('directFour','directOff'):
        return 'direct'
    return 'saved' if method in (*CORE,'legacy','disabled') else method


def dest(name,method):
    if method.endswith(CHECKED):
        source = method.removesuffix(CHECKED)
        if source not in variants(name):
            raise ValueError('No checked variant')
        return CACHE/name/'checked-rigs'/source/'clay.glb'
    if method not in ('legacy','disabled',*variants(name)):
        raise ValueError('Unknown comparison')
    p = CACHE/name/method
    return (p if cohort(method)=='saved' else p/'ten')/'clay.glb'


def inputs(name,kind):
    folder,_,_,cal = paths(name,kind)
    source = read(folder/'source.json')
    reg = read(cal/'cameras.json')
    fields = read(native(name,kind)/'registration.json')
    note = HERE/name if kind=='saved' else HERE/name/kind
    fixed = sha(cal/'cameras.json')
    support = read(HERE/name/(kind+'-support.json'))
    if (source!=read(note/'packed.json') or reg!=read(note/'cameras.json')
            or fields!=read(HERE/name/(kind+'-fields.json')) or fields['calibration']!=fixed
            or source['inputs']!=fields['inputs'] or sha(cal/'scaffold.npz')!=reg['reference']
            or reg['pack']!=sha(folder/'source.json') or support['cameras']!=fixed
            or support['archive']!=sha(cal/'support.npz')):
        raise ValueError('Changed evidence for '+name+'/'+kind)
    return dict(packed=reg['pack'],calibration=fixed,reference=reg['reference'],
                native=sha(native(name,kind)/'registration.json'),support=support['archive'],
                inputs=source['inputs'],review=source['review'],outlineOnly=source['outlineOnly'])


def design():
    dirs = [ROOT/'pipeline'/key for key in ('depth','clay')]
    # Follow-ups added after scoring have separate seals. None of these
    # modules belongs to, or is imported by, the original sealed solver.
    later = {ROOT/'pipeline/depth'/k for k in
             ('optimize.py','frontier.py','bands.py','relative.py','envelope.py','peers.py','steps.py',
              'chords.py','retention.py','silhouette.py','epipolar.py','visual_hull.py','intervals.py',
              'scanline.py','continuation.py')}
    later.add(ROOT/'pipeline/clay/balance.py')
    later.add(ROOT/'pipeline/clay/continuation.py')
    files = sorted([p for d in dirs for p in d.glob('*.py') if p not in later]+[
        ROOT/'pipeline'/k for k in ('raster.cpp','raster.py','base.py','conform.py','multifit.py',
                                     'turnaround/fields.py','turnaround/sampling.py')])
    actual = read(PRECISION)
    if actual['sha256']!=sha(HERE/'tolerances.json') or actual['limits']!=read(HERE/'tolerances.json')['limits']:
        raise ValueError('Different frozen tolerances')
    return dict(development='orla/saved',reserved='arun solver response and independent synthetic camera',
        protocol=sha(HERE/'protocol.md'),tolerances=actual['sha256'],recipe=asdict(depth_fit.Recipe()),
        methods=COUNT,code={str(f.relative_to(ROOT)):sha(f) for f in files},
        sources={name:{k:inputs(name,k) for k in keys} for name,keys in SOURCES.items()},
        historical={name:sha(BASE/name/'clay.glb') for name in SOURCES})


def verify(create=False):
    content = design()
    if create and not FREEZE.exists():
        save(FREEZE,dict(utc=datetime.now(timezone.utc).isoformat(),design=content))
    if read(FREEZE)['design']!=content:
        raise ValueError('Different study design or observations. Preserve the existing experiment.')
    print('Design',sha(FREEZE),'precision',content['tolerances'],flush=True)


def run_command(name,method,run):
    """The direct ten-view candidate is built through the user command."""
    source = read(HERE/'cases.json')[name]
    cmd = ['thrum.py','depth',name,f'sources/{name}/front.png','--recipe',f'sources/{name}/recipe.json',
           '--offline','--atlas',source['atlas']]
    if source['atlas']!=source['fields']:
        cmd += ['--fields',source['fields']]
    print('.venv/bin/python',' '.join(cmd),flush=True)
    env = dict(os.environ,THRUM_OFFLINE='1')
    env.pop('PYTHONPATH',None)
    output = HERE/'checks'/('cli-'+name+'.txt')
    with output.open('w') as log:
        proc = subprocess.Popen([sys.executable,'-u',*cmd],cwd=ROOT,env=env,stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,text=True)
        result = None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if line.startswith('Private candidate '):
                result = Path(line.split(' SHA256')[0].removeprefix('Private candidate '))
            if line.startswith(('Private candidate ','Experimental only.')):
                print(line.strip(),flush=True)
        if proc.wait()!=0 or not result:
            raise RuntimeError('See '+str(output))
    import shutil
    out = dest(name,method)
    out.parent.mkdir(parents=True,exist_ok=True)
    for k in ('clay.glb','cage.npz','report.json','score.json'):
        shutil.copyfile(result.with_name(k),out.with_name(k))
    run.update(command=cmd,cliPath=str(result.relative_to(ROOT)),score=sha(out.with_name('score.json')))
    return read(out.with_name('report.json'))


def experiment(name,method):
    start = time.monotonic()
    key = cohort(method)
    folder,_,_,cal = paths(name,key)
    view = native(name,key)
    file = dest(name,method)
    count = COUNT.get(method,10)
    recipe = replace(depth_fit.Recipe(),use_depth=method not in ('off','directOff'))
    print('Fit',name,method,count,key,flush=True)
    raw,_,_,_,reg = registration.load(folder,cal)
    study = dict(name=name,method=method,source=key,design=sha(FREEZE),count=count,
                 experimental=True,sections={})

    def trace(label,v,t):
        trace = surface(v,t)
        study['sections'][label] = trace
        print(label,profile(trace),flush=True)
    s = Surface(raw)
    trace('camera scaffold',s.smooth(raw),s.tri)
    if method=='direct':
        stats = run_command(name,method,study)
    else:
        stats = depth_fit.fit(folder,cal,file,count=count,recipe=recipe,trace=trace,native=view)
    if (stats['calibration']!=sha(cal/'cameras.json') or stats['native']!=sha(view/'registration.json')
            or stats['recipe']!=asdict(recipe) or stats['sha256']!=sha(file)
            or stats['published'] or stats['cageHash']!=sha(file.with_name('cage.npz'))):
        raise ValueError('Wrong export, recipe or observations')
    camera_names = set(stats['views'])
    assert len(camera_names-{'atlasFront'})==count
    assert set(registration.MAIN).issubset(camera_names)
    assert (count in (6,10))==set(registration.POLES).issubset(camera_names)
    with np.load(file.with_name('cage.npz')) as cage:
        body = cage['body']
        s = Surface(body)
        trace('saved cage',s.smooth(body),s.tri)
        vertices,faces = Rig(file).parts['Skin']
        neutral = cage['subdivision']
        trace('saved subdivision',neutral,faces)
        exact = neutral+cage['offsets']
        trace('export input',exact,faces)
        diff = np.linalg.norm(vertices-exact,axis=1)
        study['storageMaxMm'] = float(diff.max())
        assert np.allclose((exact*.001).astype('f').astype(float)*1000.,vertices,atol=1.e-6,rtol=0.)
    trace('GLB',vertices,faces)
    study.update(elapsed=round(time.monotonic()-start,3),asset=str(file.relative_to(ROOT)),fit=stats)
    save(HERE/name/'fits'/(method+'.json'),study)
    print('Done',name,method,stats['sha256'],study['elapsed'],'s',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',action='store_true',help='Create the recipe seal once, before running')
    parser.add_argument('tasks',nargs='*',help='Person or person/method')
    args = parser.parse_args()
    verify(args.freeze)
    for pair in args.tasks:
        subject,_,what = pair.partition('/')
        for label in ([what] if what else variants(subject)):
            if label not in variants(subject):
                parser.error('Unscheduled study method')
            experiment(subject,label)
