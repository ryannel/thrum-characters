"""One-variable range encoding test using the reviewed direct atlas.

The camera and scale anchor, landmarks, normal field, raster, decoder, solve
recipe and tolerance are held fixed. Only the depth request and corresponding
whole-image affine gauge can vary. Keep every rejection and score.
"""
import argparse
from common import HERE, CACHE, read, save, sha, np
from compare import check_export
from experiment import FREEZE,verify
import data, fields, support, palette
from clay import depth_fit
from clay.verify import Rig
from sculpt.finish import fit as finish
from turnaround.workflow import compare
from trace import surface, profile


def observe(name,kind='wide'):
    data.stage(name,kind)
    fields.run(name,kind)
    palette.run(name,kind)
    support.support(name,kind)


def solve(name):
    root,_,_,cal = data.paths(name,'wide')
    export = CACHE/name/'wide/range/clay.glb'
    manifest = fields.native(name,'wide')
    original = check_export(name,'direct')
    reg = read(cal/'cameras.json')
    old = read(HERE/name/'direct/cameras.json')
    if (reg['reference']!=old['reference'] or reg['review']!=old['review'] or
            any(r['camera']!=old['views'][k]['camera'] for k,r in reg['views'].items()) or
            {**reg['inputs'],'depth':old['inputs']['depth']}!=old['inputs']):
        raise ValueError('Different camera or conditioning')
    result = depth_fit.fit(root,cal,export,native=manifest)
    if result['recipe']!=read(FREEZE)['design']['recipe']:
        raise ValueError('Wrong solver')
    checked = export.parent/'checked/clay.glb'
    clearance = finish(export,cal,checked)
    ruler = surface(*Rig(export).parts['Skin'])
    print('Profile',profile(ruler),'mm',sha(export),flush=True)
    save(HERE/name/'wide/fit.json',dict(frozen=sha(FREEZE),fit=result,checked=clearance,section=ruler))
    limits = read(HERE/'tolerances.json')['limits']
    for target,methods in [('wide',dict(direct=original,wide=export)),('direct',dict(wide=export)),
                           ('saved',dict(wide=export))]:
        for label,model in methods.items():
            dest = fields.native(name,target)
            camera = data.paths(name,target)[3]
            print(name,target,label,sha(model),flush=True)
            test = compare(model,read(camera/'cameras.json'),camera,
                           read(dest/'registration.json'),dest,limits)
            save(HERE/name/'wide'/f'{label}-on-{target}.json',test)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('name')
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--solve',action='store_true')
    group.add_argument('--repeat',action='store_true')
    ns = ap.parse_args()
    verify()
    if ns.solve:
        solve(ns.name)
    else:
        observe(ns.name,'wide-repeat' if ns.repeat else 'wide')
