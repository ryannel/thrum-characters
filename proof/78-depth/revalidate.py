"""Run the repository glTF validator against the exact recorded export roster."""
from common import HERE, ROOT, sha, save, read
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path


def main():
    expected = {}
    for path in sorted((HERE/'checks').glob('glb*.json')):
        for k,r in read(path).items():
            if k in expected or not k.endswith('.glb') or not (ROOT/k).resolve().is_relative_to(ROOT/'.cache/depth78'):
                raise ValueError(f'Unexpected validation entry in {path.name} for {k}')
            expected[k] = r
    if not expected:
        raise ValueError('Missing validation roster')
    roster = {k:sha(ROOT/k) for k in expected}
    with TemporaryDirectory() as working:
        out = Path(working)/'issues.json'
        subprocess.run(['node','scripts/validate.mjs','--out',str(out),*expected],check=True,cwd=ROOT)
        result = read(out)
        if result!=expected or any(v['numErrors'] or v['numWarnings'] for v in result.values()):
            raise ValueError('New validation result')
    for key in expected:
        if sha(ROOT/key)!=roster[key]:
            raise ValueError('Export changed during validation')
    print('Revalidated',len(roster),'files with zero errors and zero warnings')
    save(HERE/'checks/validated-exports.json',roster)


if __name__=='__main__':
    main()
