"""Repeat the probe in a temporary project containing only pre-Studio observations."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def main():
    report = json.loads((HERE/'report.json').read_text())
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        dest = root/'proof'/HERE.name
        dest.mkdir(parents=True)
        shutil.copy2(HERE/'probe.py', dest)
        (root/'pipeline').mkdir()
        for p in (ROOT/'pipeline').iterdir():
            if p.suffix in ('.py','.cpp'):
                shutil.copy2(p,root/'pipeline')
        (root/'.cache').mkdir()
        if (ROOT/'.cache/libraster.so').exists():
            shutil.copy2(ROOT/'.cache/libraster.so',root/'.cache')
        (root/'templates').mkdir()
        for name in ('base.obj','recipe.json','targets'):
            (root/'templates'/name).symlink_to(ROOT/'templates'/name)
        for name in report:
            d = root/'sources'/name
            d.mkdir(parents=True)
            for entry in ('recipe.json','front.points.json','face.points.json','front.png',
                          'depth.png','normal.png','mask.png','views.png',
                          'depth.json','normal.json','mask.json','views.json'):
                (d/entry).symlink_to(ROOT/'sources'/name/entry)
        env = dict(os.environ,THRUM_OFFLINE='1',PYTHONPATH=str(root/'pipeline'),
                   MPLCONFIGDIR=str(ROOT/'.cache/mpl'),OPENBLAS_NUM_THREADS='1')
        def run(*cmd):
            subprocess.run([sys.executable,*cmd],cwd=root,env=env,check=True)
        run('-c', 'from landmarks import split,ROOT\nfor d in (ROOT/"sources").iterdir(): split(d)')
        run(str(dest/'probe.py'), *report, '--out', str(dest))
        isolated = json.loads((dest/'report.json').read_text())
        for r in report.values():
            r['meanErrorMm'].pop('export',None)
        if report != isolated:
            raise RuntimeError('Isolated results differ from the recorded comparison')
        print('Matched all reported non-export metrics using independent panel splits.')

if __name__ == '__main__':
    main()
