"""Offline build driver. Each process sees exactly one declarative subject and outfit."""
from pathlib import Path
import os,json,subprocess,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'workspace/m2-full'
cfg=json.loads((HERE/'cast_config.json').read_text())
jobs=[*cfg['subjects'],'wardrobe_swap']
stages=('extract','face','preflight','wardrobe','groom','detail','materials','master','runtime','readback','audit','lod','deformation','render')

def build(job,steps=stages):
    assert job in jobs
    from freeze import freeze
    revision=freeze()
    cache=OUT/job/'tmp'
    (cache/'home').mkdir(parents=True,exist_ok=True)
    paths=[HERE,ROOT,*(ROOT/'spikes'/s for s in ('m0d-gnm-master','m0-anatomy','m0c-vertical-slice'))]
    env=dict(os.environ,M2_JOB=job,PYTHONPATH=os.pathsep.join(map(str,paths)),PYTHONDONTWRITEBYTECODE='1',
        THRUM_OFFLINE='1',TMPDIR=str(cache),HOME=str(cache/'home'),XDG_CACHE_HOME=str(cache/'cache'),
        VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    (cache.parent/"revision.txt").write_text(revision+"\n")
    for stage in steps:
        assert stage in stages
        args=['audit.py','lod'] if stage=='lod' else [stage+'.py']
        log=cache/(stage+'.log')
        print(job,stage,flush=True)
        with log.open('w') as stream:
            result=subprocess.run([sys.executable,'-B',HERE/args[0],*args[1:]],env=env,cwd=ROOT,
                stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{log}\n'+log.read_text()[-1500:])

if __name__=='__main__':
    build(sys.argv[1],sys.argv[2:] or stages)
