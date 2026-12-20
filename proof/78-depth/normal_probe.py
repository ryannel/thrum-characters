"""Swap only the measured normal field, keeping every depth ray and pose fixed."""
import argparse
import shutil
import numpy as np
from common import HERE,ROOT,CACHE,read,sha,save
from data import paths,new_source
from fields import native
from experiment import FREEZE,verify
from compare import check_export
from clay import depth_fit,registration
from clay.observations import shrink,rgb,DENSE,all_views
from clay.verify import Rig
from sculpt.finish import fit as finish
from trace import surface,profile
from turnaround import capture,admit
from turnaround.fields import audit,measurement,distribution
from turnaround.workflow import compare

KIND = 'normal-control'


def observe(name):
    old,atlas,fields,cal = paths(name,'direct')
    source,_,_,fixed = paths(name,KIND)
    root = HERE/name/KIND
    study = read(HERE/name/'direct-fields.json')
    reg = read(cal/'cameras.json')
    review = read(atlas/'review.json')
    plate,_,ref,row = new_source(name)
    assert plate==atlas
    colour = admit.approved(atlas,ref,row['review'],legacy=row['previous'])
    normal = CACHE/'captures'/KIND/name/'normal.png'
    receipt = capture.check(normal,'normal',colour,normal_control=True)
    assert receipt['approvedReview']==row['review']==reg['review']
    assert reg['pack']==sha(old/'source.json') and study['calibration']==sha(cal/'cameras.json')
    source.mkdir(parents=True,exist_ok=True)
    fixed.mkdir(parents=True,exist_ok=True)
    actual = read(old/'source.json')
    actual['inputs']['normal'] = sha(normal)
    sheet = rgb(normal)
    assert list(sheet.shape[1::-1])==review['size']
    for part in ('fit','test'):
        with np.load(old/(part+'.npz'),allow_pickle=False) as store:
            data = dict(store)
        for k,r in zip(DENSE,review['cells'],strict=True):
            l,t,u,b = r['crop']
            if k+'_normal' in data:
                data[k+'_normal'] = shrink(sheet[t:b,l:u])
        path = source/(part+'.npz')
        np.savez(path,**data)
        actual[part] = sha(path)
    del sheet
    shutil.copyfile(old/'identity.npy',source/'identity.npy')
    save(source/'source.json',actual)
    panels = all_views(source)[0]
    for k,item in reg['views'].items():
        if panels[k].normal is None or panels[k].ious[0]!=item['fieldIoU'][0]:
            raise ValueError('Missing registered field for '+k)
        item['fieldIoU'] = panels[k].ious
    reg['pack'] = sha(source/'source.json')
    reg['inputs'] = actual['inputs']
    reg['fixedSource'] = study['calibration']
    reg['sourceOfCameraSelection'] = 'direct'
    save(fixed/'cameras.json',reg)
    shutil.copyfile(cal/'scaffold.npz',fixed/'scaffold.npz')
    save(root/'packed.json',actual)
    save(root/'cameras.json',reg)
    registration.load(source,fixed)
    cache = native(name,KIND)
    raw = audit(atlas,fields/'depth.png',normal,fixed,cache)
    save(root/'fields.json',raw)
    pairs = dict(protocol=sha(HERE/'normal-protocol.md'),source=sha(HERE/name/'direct-fields.json'),
                 control=sha(root/'fields.json'),review=reg['review'],views={})
    for k in DENSE:
        a,b = (values['views'][k] for values in (raw,study))
        assert all(a[t]==b[t] for t in ('camera','reference','size','mask','source','normalSigns'))
        x = measurement(cache,k,raw,normals=True)
        y = measurement(native(name,'direct'),k,study,normals=True)
        active = (x.normal!=0).any(2)&(y.normal!=0).any(2)
        dot = np.einsum('ij,ij->i',x.normal[active],y.normal[active])
        values = np.rad2deg(np.arccos(np.clip(dot,-1.,1.)))
        record = dict(bothNormals=distribution(values))
        for test in ('colourNormal','depthNormal'):
            left,right = ({tuple(pt[:2]):pt for pt in tab['interior'][test]['tiles']} for tab in (a,b))
            keys = sorted(left.keys()&right.keys())
            common = [q for q in keys if left[q][-1] and right[q][-1]]
            rec = dict(tiles=len(keys),paired=len(common))
            for which,table in [('earlier',left),('current',right)]:
                tiles = [table[q] for q in keys if table[q][-1]]
                rec[which] = dict(resolved=len(tiles),within1=sum(float(np.hypot(*p[2:4]))<=1 for p in tiles),
                       within2=sum(float(np.hypot(*p[2:4]))<=2 for p in tiles),
                       pairedPx=distribution([np.hypot(*table[q][2:4]) for q in common]))
            record[test] = rec
        pairs['views'][k] = record
    save(root/'paired.json',pairs)
    print(name,'fixed depth, masks, cameras, sign conventions in every view',flush=True)


def solve(name):
    folder,_,_,cal = paths(name,KIND)
    path = CACHE/name/KIND/'fit/clay.glb'
    root = HERE/name/KIND
    field = native(name,KIND)
    source = check_export(name,'direct')
    reg = read(cal/'cameras.json')
    base = read(HERE/name/'direct/cameras.json')
    assert reg['fixedSource']==sha(HERE/name/'direct/cameras.json')
    assert reg['reference']==base['reference']
    for k,v in base['views'].items():
        assert all(v[f]==reg['views'][k][f] for f in ('pose','camera','calibration','normalSigns','silhouette'))
    for k in ('fields','cameras'):
        assert sha(root/(k+'.json'))==sha((field/'registration.json') if k=='fields' else (cal/'cameras.json'))
    result = depth_fit.fit(folder,cal,path,native=field)
    assert result['recipe']==read(FREEZE)['design']['recipe']
    checked = path.parent/'checked/clay.glb'
    clearance = finish(path,cal,checked)
    ruler = surface(*Rig(path).parts['Skin'])
    print('Profile',profile(ruler),'mm',sha(path),flush=True)
    save(root/'fit.json',dict(frozen=sha(FREEZE),fit=result,checked=clearance,section=ruler))
    limits = read(HERE/'tolerances.json')['limits']
    for target in ('direct','saved'):
        cache = native(name,target)
        camera = paths(name,target)[3]
        print(name,target,sha(path),flush=True)
        test = compare(path,read(camera/'cameras.json'),camera,read(cache/'registration.json'),cache,limits)
        save(root/('control-on-'+target+'.json'),test)
        assert sha(source)==read(HERE/name/'scores'/target/'direct.json')['glb']


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('name')
    ap.add_argument('--solve',action='store_true')
    ns = ap.parse_args()
    verify()
    if ns.solve:
        solve(ns.name)
    else:
        observe(ns.name)
