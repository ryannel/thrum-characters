"""Verify the same edited sections after eye clearance and swept motion."""
import sys
from common import HERE,sha,read,save,np
from strip_response import file,SIGNS,response,strip
from compare import check_export
from clay.verify import Rig
from sculpt.finish import fit
from failure import depths
from runpy import run_path
from render import Source
from inserts import lock,SEAL

certify = run_path(str(HERE/'motion.py'))['certify']


def cleared(s,m,k):
    return file(s,m,k).parent/'checked/clay.glb'


def run(n,m):
    s = Source(n,'saved')
    root = HERE/n/'section-response'
    parent = root/(m+'.json')
    meta = read(parent)
    raw = check_export(n,m)
    checked = check_export(n,m+'-checked')
    assert sha(raw)==meta['base']
    print(n,m,flush=True)
    stats = dict(inputs=sha(parent),program=sha(HERE/'strip_finish.py'),seating=sha(SEAL),
                 base=sha(checked),published=False)
    profiles = {}
    def record(label,source,final):
        a,b = [strip(depths(*Rig(p).parts['Skin'])) for p in (source,final)]
        profiles[label] = b
        return float(abs(a['depth']-b['depth']).max())
    stats['baseChangeMm'] = record('baseline',raw,checked)
    for k in SIGNS:
        source,path = file(s,m,k),cleared(s,m,k)
        assert meta[k]['sha256']==sha(source)
        report = fit(source,s.cal,path)
        assert report['parent']==sha(source) and report['after']['clear'] and report['sha256']==sha(path)
        motion = certify(path)
        assert motion['passed'] and motion['glb']==report['sha256']
        stats[k] = dict(fit=report,sweep=motion,stripChangeMm=record(k,source,path))
        print(k,'satellite area before and after',
             *[round(sum(r['satelliteMm2'] for r in report[when]['optical']),4)
                  for when in ('before','after')],'strip change',stats[k]['stripChangeMm'],flush=True)
    d = read(root/'inputs.json')
    stats['effect'] = response(profiles['minus'],profiles['baseline'],profiles['plus'],np.array(d['intendedMm']))
    print(n,m,'raw gain',meta['effect']['gain'],'checked gain',stats['effect']['gain'],flush=True)
    save(root/(m+'-checked.json'),stats)


if __name__=='__main__':
    lock()
    for arg in sys.argv[1:]:
        run(*arg.split('/'))
