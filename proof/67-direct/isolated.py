"""Rebuild in an allowlisted project and check GLB files before copying to study storage."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from PIL import Image
from capture import HERE, ROOT, SIDES, roster, sha

def proof(names):
    evidence={}
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        launch=root/'proof'/HERE.name
        launch.mkdir(parents=True)
        for script in ('capture.py','head.py','locks.py','build.py'):
            shutil.copy2(HERE/script,launch)
        study=root/'proof/66-template-fit'
        study.mkdir()
        shutil.copy2(ROOT/'proof/66-template-fit/probe.py',study)
        (root/'pipeline').mkdir()
        for p in (ROOT/'pipeline').iterdir():
            if p.suffix in ('.py','.cpp'):
                shutil.copy2(p,root/'pipeline')
        (root/'.cache').mkdir()
        if (ROOT/'.cache/libraster.so').exists():
            shutil.copy2(ROOT/'.cache/libraster.so',root/'.cache')
        (root/'templates').mkdir()
        for item in ('base.obj','recipe.json','targets'):
            (root/'templates'/item).symlink_to(ROOT/'templates'/item)
        inputs=['recipe.json','concept.png','front.points.json','concept.points.json','face.points.json']
        for k in ('front','normal','mask','views','depth','hair/views'):
            inputs.extend([k+'.png',k+'.json'])
        for k in ('face',*SIDES):
            inputs.append('hair/'+k+'.png')
            for kind in ('normal','depth'):
                inputs.extend([f'hair/{k}-{kind}.'+ext for ext in ('json','png')])
        for name in names:
            d=root/'sources'/name
            (d/'hair').mkdir(parents=True)
            for entry in inputs:
                (d/entry).symlink_to(ROOT/'sources'/name/entry)
        env=dict(os.environ,THRUM_OFFLINE='1',PYTHONPATH=str(root/'pipeline'),OPENBLAS_NUM_THREADS='1')
        subprocess.run([sys.executable,'-c','from landmarks import split,ROOT\nfor d in (ROOT/"sources").iterdir(): split(d)'],
                       cwd=root,env=env,check=True)
        subprocess.run([sys.executable,str(launch/'build.py'),*names],cwd=root,env=env,check=True)
        for name in names:
            incoming=launch/name
            current=HERE/name
            current.mkdir(exist_ok=True)
            digest=sha(incoming/'head.glb')
            previous=sha(current/'head.glb') if (current/'head.glb').exists() else None
            evidence[name]=dict(sha256=digest,previousSha256=previous,identical=previous==digest)
            print(name,'identical to previous preview:',previous==digest,flush=True)
        checked=launch/'validation.json'
        subprocess.run(['node',str(ROOT/'scripts/validate.mjs'),'--out',str(checked),
                        *[str(launch/k/'head.glb') for k in names]],check=True,cwd=root)
        for name in names:
            for file in ('report.json','head.glb','study.jpg','shape.jpg'):
                shutil.copy2(launch/name/file,HERE/name/file)
        (HERE/'isolation.json').write_text(json.dumps(dict(inputs=inputs,models=evidence),indent=2)+'\n')
        result=json.loads(checked.read_text())
        public={f'proof/67-direct/{Path(k).parent.name}/head.glb':v for k,v in result.items()}
        (HERE/'validation.json').write_text(json.dumps(public,indent=2)+'\n')
        out=Image.new('RGB',(1400,len(names)*350))
        for i,k in enumerate(names):
            with Image.open(HERE/k/'study.jpg') as img:
                out.paste(img.resize((1400,350)),(0,350*i))
        out.save(HERE/'turns.jpg',quality=92)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    proof(roster(p.parse_args().names))
