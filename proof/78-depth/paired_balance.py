"""One sealed post-fit experiment on silhouette support and coupled relief."""
import argparse
from datetime import datetime,timezone
from time import monotonic
from runpy import run_path
from common import HERE,ROOT,CACHE,read,sha,save,np
from experiment import SOURCES,FREEZE
from inserts import lock
from compare import check_export
from fields import native
from data import paths
from trace import surface,profile
from clay import score
from revisions import balance, original
from clay.verify import Rig
from turnaround.workflow import compare
from turnaround.fields import measurement
import profiles

METHODS = dict(saved='ten',direct='direct')
SEAL = HERE/'balance-design.json'
certify = run_path(str(HERE/'motion.py'))['certify']


def design():
    sources = {}
    for name in SOURCES:
        sources[name] = {key:sha(check_export(name,method+'-checked')) for key,method in METHODS.items()}
    files = ['pipeline/depth/relative.py','pipeline/depth/envelope.py','pipeline/clay/balance.py']
    return dict(base=sha(FREEZE),clearance=sha(HERE/'inserts.json'),
                program={file:sha(original(ROOT/file)) for file in files},sources=sources,
                limits=sha(HERE/'tolerances.json'),development='orla/saved',
                scope='Secondary assessment on already studied people. No fresh holdout.')


def seal(create=False):
    lock()
    doc = design()
    if create and not SEAL.exists():
        save(SEAL,dict(utc=datetime.now(timezone.utc).isoformat(),design=doc))
    if read(SEAL)['design']!=doc:
        raise ValueError('Different model, source or follow-up settings')


def run(name,kind,*,measure=False,pilot=False,directory='balanced',model=None,policy=design):
    t0 = monotonic()
    label = METHODS[kind]
    original = check_export(name,label+'-checked')
    prior = read(HERE/name/'scores'/kind/(label+'-checked.json'))
    if directory not in ('balanced','visibility','boundary'):
        raise ValueError('Unlisted experiment')
    file = CACHE/name/directory/label/'clay.glb'
    note = CACHE/name/directory if pilot else HERE/name/directory
    src,_,_,cal = paths(name,kind)
    dataset = native(name,kind)
    raw = read(dataset/'registration.json')
    reg = read(cal/'cameras.json')
    limits = read(HERE/'tolerances.json')['limits']
    assert sha(original)==prior['glb']
    print(name,kind,'from',sha(original),flush=True)
    if measure:
        checked = read(file.with_name('report.json'))
    elif model is not None:
        checked = model(src,cal,dataset,original,file,limits)
    else:
        checked = balance.fit(src,cal,dataset,original,file,limits)
    assert (checked['parent']==sha(original) and checked['sha256']==sha(file)
            and checked['calibration']==prior['calibration'] and checked['native']==prior['evidence']
            and checked['limits']==limits and checked['after']['clear'])
    assert checked['cageHash']==sha(file.with_name('cage.npz'))
    report = dict(checked=checked,design=policy(),glb=sha(file),published=False)
    report['section'] = surface(*Rig(file).parts['Skin'])
    print('Profile',profile(report['section']),'accepted',checked['trials'][-1]['gain'],flush=True)
    report['sweep'] = certify(file)
    assert report['sweep']['passed']
    print('Score',name,label,sha(file),flush=True)
    result = compare(file,reg,cal,raw,dataset,limits)
    assert result['glb']==report['glb']
    assert all(result[k]==prior[k] for k in ('calibration','evidence','limits'))
    test = score.Fixture.load(cal,reg).geometry(file)[0]
    report['coverage'] = {}
    for key,r in result['views'].items():
        view = measurement(dataset,key,raw)
        base = prior['views'][key]
        archive = HERE/base['archive']['file']
        assert sha(archive)==base['archive']['sha256']
        with np.load(archive,allow_pickle=False) as rec:
            hits = np.isfinite(rec['renderedMm'])
        seen = view.render(*test)[0]>=0
        new = int((view.valid&~hits&seen).sum())
        lost = int((view.valid&hits&~seen).sum())
        assert not lost and new==r['depth']['covered']-base['depth']['covered']
        report['coverage'][key] = dict(gained=new,lost=lost)
        print(name,label,key,'gained',new,'lost',lost,'percentage points',
              *[round(100*(r[k]['within']-base[k]['within']),5)
                for k in ('depth','local','fine')],flush=True)
    report['elapsed'] = monotonic()-t0
    save(note/(kind+'.json'),report)
    save(note/(kind+'-scores.json'),result)
    curves = profiles.compare(profiles.Source(name,kind),{directory:file})
    save(note/(kind+'-outlines.json'),curves)
    print('Elapsed',round(monotonic()-t0,1),flush=True)
    return file,report,result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks',nargs='*')
    parser.add_argument('--seal',action='store_true')
    parser.add_argument('--measure',action='store_true')
    parser.add_argument('--pilot',action='store_true')
    args = parser.parse_args()
    if args.pilot:
        if args.tasks!=['orla/saved'] or SEAL.exists():
            parser.error('Only one pilot before the policy seal')
    else:
        if args.measure:
            parser.error('Rebuild under the seal')
        seal(args.seal)
    for job in args.tasks:
        run(*job.split('/'),measure=args.measure,pilot=args.pilot)
