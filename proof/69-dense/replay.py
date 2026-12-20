"""Reconstruct in a temporary project containing only allowlisted source assets."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from hashlib import sha256

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent/'67-direct'


def run(name):
    inputs = json.loads((PRIOR/'isolation.json').read_text())['inputs']
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        launch = root/'proof'/HERE.name
        out = launch/name
        out.mkdir(parents=True)
        for group, patterns in [('pipeline', ('*.py','*.cpp')), ('proof/66-template-fit', ('probe.py',)),
                                ('proof/67-direct', ('head.py','capture.py','build.py','locks.py')),
                                ('proof/'+HERE.name, ('reconstruct.py','atlas_profiles.py','ear_check.py'))]:
            (root/group).mkdir(exist_ok=True)
            for pattern in patterns:
                for p in (ROOT/group).glob(pattern):
                    shutil.copy2(p,root/group)
        assets = ['templates/'+k for k in ('base.obj','recipe.json','targets')]
        assets += ['.cache/libraster.so','.cache/face_landmarker.task']
        assets += [f'sources/{name}/'+k for k in inputs]
        assets += [f'proof/68-ten-view/flat/{name}/'+k for k in ('sheet.jpg','sheet.json','review.json')]
        assets += [f'proof/{HERE.name}/{name}/{k}.{ext}' for k in ('depth','normal') for ext in ('png','json')]
        for rel in assets:
            if not (ROOT/rel).exists():
                raise FileNotFoundError(rel)
            (root/rel).parent.mkdir(exist_ok=True,parents=True)
            (root/rel).symlink_to(ROOT/rel)
        env = dict(os.environ, THRUM_OFFLINE='1', PYTHONPATH=str(root/'pipeline'), OPENBLAS_NUM_THREADS='1')
        subprocess.run([sys.executable,'-c','from landmarks import split,ROOT; split(ROOT/"sources"/"'+name+'")'],
                       cwd=root,env=env,check=True)
        subprocess.run([sys.executable,str(launch/'reconstruct.py'),name],cwd=root,env=env,check=True)
        model = out/'head.glb'
        validate = launch/'validation.json'
        subprocess.run(['node',str(ROOT/'scripts/validate.mjs'),'--out',str(validate),str(model)],cwd=root,check=True)
        stats, = json.loads(validate.read_text()).values()
        target = HERE/name
        digest = sha256(model.read_bytes()).hexdigest()
        prev = target/'head.glb'
        print('GLB',digest,'identical to previous run:',prev.exists() and sha256(prev.read_bytes()).hexdigest()==digest)
        for f in ('study.jpg','shape.jpg','registration.jpg','report.json','head.glb'):
            shutil.copy2(out/f,target/(f+'.pending'))
            (target/(f+'.pending')).replace(target/f)
        (HERE/'validation.json').write_text(json.dumps({str(prev.relative_to(ROOT)):stats},indent=2)+'\n')
        (HERE/'inputs.json').write_text(json.dumps(assets,indent=2)+'\n')


if __name__ == '__main__':
    run('orla')
