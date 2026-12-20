"""Only the six new seed trials. No automatic retries or maps."""
from trial import PEOPLE,SEEDS,folder,read,run
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,sys


def take(name,seed,hybrid):
    print(name,seed,'colour only',flush=True)
    subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('trial.py')),name,str(seed),'--paid']+(['--hybrid'] if hybrid else []),check=True)
    r=read(folder(name,seed,hybrid)/'review.json')
    print(name,seed,r['sha256'],r['blocked'],flush=True)


if __name__=='__main__':
    hybrid=sys.argv[1:]==['--hybrid','--paid']
    if not hybrid and sys.argv[1:]!=['--paid']:
        raise SystemExit('Specify --paid for six new images')
    for name in PEOPLE:
        assert (folder(name,SEEDS[0],hybrid)/'review.json').exists()
    with ThreadPoolExecutor(max_workers=2) as workers:
        for seed in SEEDS[1:]:
            tasks=[workers.submit(take,name,seed,hybrid) for name in PEOPLE]
            for f in tasks:
                f.result()
