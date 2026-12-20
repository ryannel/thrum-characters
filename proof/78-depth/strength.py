"""One physical alternative to the fixed normal moment weights.

This follow-up is separate from the pre-registered study. Set the normal
length from the *input* slope disagreement at each resolution. Do not select
a camera, vertex or region by looking at an exported result.
"""
import sys
import time
from dataclasses import replace
from common import HERE, ROOT, CACHE, read, save, sha, np
from compare import check_export
from experiment import FREEZE,verify
from data import paths
from fields import native
from clay import depth_fit
from clay.verify import Rig
from sculpt.finish import fit as finish
from turnaround.workflow import compare
from trace import surface,profile


def strength(reg,raw,limits):
    keys = ('atlasFront' if 'atlasFront' in reg['views'] else 'front','left','rear','right')
    report = {}
    for key,index in [('slopes',1),('fine_slopes',0)]:
        slopes = [raw['views'][k]['slope'][index] for k in keys]
        angles = [s['degrees']['median'] for s in slopes]
        angle = np.deg2rad(np.median(angles))
        # A directional projection of a tangent gradient has half its
        # squared length on average. Normalise the range and tangent
        # terms by a typical single-map noise and a measured slope.
        sigma = limits['depth']['toleranceSpan']/1.96
        value = float(np.sqrt(2.)*sigma/np.tan(angle))
        report[key] = dict(radiusMm=slopes[0]['radiusMm'],angles=angles,value=value,
                           mm=value*reg['span'])
    return report


def run(name,kind):
    start = time.monotonic()
    folder,_,_,cal = paths(name,kind)
    reg = read(cal/'cameras.json')
    raw = read(native(name,kind)/'registration.json')
    limits = read(HERE/'tolerances.json')['limits']
    weights = strength(reg,raw,limits)
    recipe = replace(depth_fit.Recipe(),**{k:v['value'] for k,v in weights.items()})
    print('Follow-up',name,kind,weights,flush=True)
    file = CACHE/name/'strength'/kind/'clay.glb'
    stats = depth_fit.fit(folder,cal,file,native=native(name,kind),recipe=recipe)
    final = file.parent/'checked/clay.glb'
    safety = finish(file,cal,final)
    sections = surface(*Rig(final).parts['Skin'])
    print('Profile',profile(sections),'mm',sha(final),flush=True)
    root = HERE/name/'strength'
    save(root/(kind+'.json'),dict(design=sha(FREEZE),weights=weights,fit=stats,checked=safety,
                                     sections=sections,elapsed=time.monotonic()-start))
    scores = compare(final,reg,cal,raw,native(name,kind),limits)
    save(root/(kind+'-scores.json'),scores)
    if kind!='saved':
        cal = paths(name,'saved')[-1]
        scores = compare(final,read(cal/'cameras.json'),cal,read(native(name,'saved')/'registration.json'),
                         native(name,'saved'),limits)
        save(root/(kind+'-on-saved.json'),scores)


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        run(*arg.split('/'))
