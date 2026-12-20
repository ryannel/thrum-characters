"""Paired post-fit experiment on saved cages. No change to the original study."""
import argparse
from datetime import datetime, timezone
import time
from common import HERE, ROOT, CACHE, read, save, sha
from experiment import SOURCES, FREEZE, CHECKED, verify, variants, cohort, dest
from compare import check_export
from data import paths
from trace import surface, profile
from sculpt.finish import fit
from clay.verify import Rig

SEAL = HERE/'inserts.json'


def lock(create=False):
    verify()
    files = sorted((ROOT/'pipeline/sculpt').glob('*.py'))
    content = dict(design=sha(FREEZE),code={str(f.relative_to(ROOT)):sha(f) for f in files},
        sources={n:{m:sha(check_export(n,m)) for m in variants(n)} for n in SOURCES},
        purpose='Post-evaluation exterior lid clearance, identical calibration and tolerances.')
    if create and not SEAL.exists():
        save(SEAL,dict(utc=datetime.now(timezone.utc).isoformat(),extension=content))
    if read(SEAL)['extension']!=content:
        raise ValueError('Different source experiment or insert treatment')
    print('Follow-up',sha(SEAL),flush=True)


def evaluate(name,label):
    start = time.monotonic()
    key = cohort(label)
    method = label+CHECKED
    cal = paths(name,key)[3]
    target = dest(name,method)
    report = HERE/name/'fits'/(method+'.json')
    if report.exists() and target.is_file() and read(report)['extension']==sha(SEAL):
        check_export(name,method)
        print('Reused',name,method,sha(target),flush=True)
        return
    print('Fitting',name,method,flush=True)
    stats = fit(check_export(name,label),cal,target)
    v,t = Rig(target).parts['Skin']
    section = surface(v,t)
    if stats['parent']!=read(SEAL)['extension']['sources'][name][label]:
        raise ValueError('Wrong parent')
    study = dict(name=name,method=method,source=key,design=sha(FREEZE),extension=sha(SEAL),
                 experimental=True,sections={'GLB':section},elapsed=round(time.monotonic()-start,3),
                 asset=str(target.relative_to(ROOT)),fit=stats)
    save(report,study)
    print('Verified',name,method,profile(section),'SHA256',sha(target),study['elapsed'],'s')
    for test in ('before','after'):
        data = stats[test]
        print(test,'clear',data['clear'],'penetrating triangles',
              [a['intersections'] for a in data['poses']['Rest']],
              'satellite mm2',[round(o['satelliteMm2'],3) for o in data['optical']],
              'aperture IoU',[round(o['iou'],4) for o in data['optical']],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seal',action='store_true')
    parser.add_argument('tasks',nargs='*')
    args = parser.parse_args()
    lock(args.seal)
    for task in args.tasks:
        subject,_,what = task.partition('/')
        for label in ([what] if what else variants(subject)):
            if label not in variants(subject):
                parser.error('Unscheduled method')
            evaluate(subject,label)
