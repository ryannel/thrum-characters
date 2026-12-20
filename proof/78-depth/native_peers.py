"""Source-only native parallax checks. Keep straddled depths undecided."""
from dataclasses import replace
from time import monotonic
import sys
from common import HERE,CACHE,ROOT,np,save,read,sha
from fields import native
from depth.peers import Footprint,evidence
from depth.rays import digest
from turnaround.fields import measurement
from report import order

CATEGORIES = ('uncertain','supported','opposed','mixed')


def source(name,kind):
    return CACHE/name/'peers'/kind


def policy(name,kind):
    path = native(name,kind)
    raw = read(path/'registration.json')
    ref = read(HERE/name/(kind+'-fields.json'))
    assert raw==ref
    from data import paths
    cal = paths(name,kind)[-1]/'cameras.json'
    assert raw['calibration']==sha(cal)
    span = read(cal)['span']
    return dict(native=sha(path/'registration.json'),calibration=sha(cal),
                tolerance=read(HERE/'tolerances.json')['limits']['depth']['toleranceSpan']*span,
                parallax=22.5,rim=np.sqrt(2.),implementation=sha(ROOT/'pipeline/depth/peers.py'))


def run(name,kind):
    t = monotonic()
    path = native(name,kind)
    dest = source(name,kind)
    dest.mkdir(parents=True,exist_ok=True)
    raw = read(path/'registration.json')
    settings = policy(name,kind)
    def camera(key):
        with np.load(path/(key+'.npz'),allow_pickle=False) as rec:
            domain = rec['domain']
        return replace(measurement(path,key,raw),foreground=domain)
    shots = {k:camera(k) for k in order(kind)}
    # The independent portrait, where present, is a test point only.
    peers = [Footprint.from_view(v) for k,v in shots.items() if not (k=='front' and 'atlasFront' in shots)]
    assert len(peers)==10
    report = dict(settings=settings,peers=[v.view.name for v in peers],views={})
    for key,f in shots.items():
        a,b,info = evidence(f,peers,settings['tolerance'],rim=settings['rim'],
                            separation=np.deg2rad(settings['parallax']))
        assert a.max()<=len(peers) and b.max()<=len(peers)
        code = np.where(f.valid,(a>0).astype('uint8')+2*(b>0).astype('uint8'),255).astype('uint8')
        counts = {k:int(np.sum(code==i)) for i,k in enumerate(CATEGORIES)}
        total = int(f.valid.sum())
        assert sum(counts.values())==total
        for r in info.values():
            assert total==r['paired']+r['outside']+r['unknown']
            assert r['paired']==sum(r[k] for k in ('agree','behind','inFront','ambiguous'))
            assert min(r.values())>=0
        file = dest/(key+'.npz')
        np.savez_compressed(file,yes=a.astype('uint8'),no=b.astype('uint8'),code=code)
        report['views'][key] = dict(valid=total,raw=raw['views'][key]['pack'],code=digest(code),
                    file=sha(file),votes=info,groups=counts,strong=int(((a>=2)&(b==0)).sum()))
        print(name,kind,key,total,*counts.values(),round(monotonic()-t,1),flush=True)
    save(HERE/name/(kind+'-peers.json'),report)


def codes(name,kind,key,report=None):
    if report is None:
        report = read(HERE/name/(kind+'-peers.json'))
        assert report['settings']==policy(name,kind)
    path = source(name,kind)/(key+'.npz')
    row = report['views'][key]
    assert sha(path)==row['file']
    with np.load(path,allow_pickle=False) as rec:
        mask = rec['code']
        assert digest(mask)==row['code']
        return mask


if __name__=='__main__':
    for job in sys.argv[1:]:
        run(*job.split('/'))
