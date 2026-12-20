"""Where do the range observations actually support one another?

An audit on the common solver grid, before reading any new solution.
All classes still contribute to the independent native-pixel evaluation.
"""
from common import BASE, HERE, CACHE, read, save, sha, np
from data import paths
from fields import native
from clay import registration
from clay.observations import DENSE
from clay.verify import Rig
from depth.rays import digest
from depth.consistency import compare
from turnaround.sampling import survey
from turnaround.fields import packed_support
from raster import sample
import cv2
import sys
from dataclasses import replace


def classify(a,views,tolerance):
    count = int(a.valid.sum())
    confirmed = np.zeros(count,bool)
    contradicted = np.zeros(count,bool)
    rows = {}
    for key,b in views.items():
        # Require parallax. Duplicated front shots and exact opposites
        # are not independent checks on the same side of an opaque object.
        if abs(a.camera.R[2]@b.camera.R[2])>=np.cos(np.pi/8):
            continue
        violation,covered,gap = compare(a,b)
        matched = covered&(abs(gap)<=tolerance)
        fail = violation>tolerance
        confirmed |= matched
        contradicted |= fail
        rows[key] = dict(common=int(covered.sum()),matched=int(matched.sum()),
            inFront=int(np.sum(covered&fail)),outside=int(np.sum(~covered&fail)),
            behindOrOccluded=int(np.sum(covered&(gap < -tolerance))))
    codes = np.zeros(a.z.shape,'uint8')
    codes[a.valid] = 1+confirmed.astype('uint8')+2*contradicted.astype('uint8')
    result = dict(valid=count,peers=rows,classification=digest(codes))
    names = ('unknown','corroborated','contradiction','mixed')
    for i,k in enumerate(names,1):
        result[k] = int(np.sum(codes==i))
    assert sum(result[k] for k in names)==count
    return codes,result


def support(name,cohort):
    folder,_,_,cal = paths(name,cohort)
    _,_,_,panels,report = registration.load(folder,cal)
    cutoff = read(HERE/'tolerances.json')['limits']['depth']['toleranceSpan']*report['span']
    # Select exactly the ten turnaround views. The close measurement is
    # a separate diagnostic and never counted as a second independent vote.
    source = {k:k for k in panels if k!='atlasFront'}
    if 'atlasFront' in panels:
        source['front'] = 'atlasFront'
    if set(source)!=set(DENSE):
        raise ValueError('Missing source camera')
    records = read(native(name,cohort)/'registration.json')
    if records['calibration']!=sha(cal/'cameras.json'):
        raise ValueError('Different native support')
    def observed(k,key):
        view = registration.metric_view(k,panels[key],report['views'][key])
        full = packed_support(native(name,cohort),key,view.z.shape,records)
        return replace(view,valid=view.valid&full)
    views = {k:observed(k,source[k]) for k in DENSE}
    rec = dict(cameras=sha(cal/'cameras.json'),thresholdMm=cutoff,views={},
               jawConfidence=report['jawConfidence'],surface=sha(BASE/name/'clay.glb'))
    rows = {}
    for k in (*DENSE,*(['portrait'] if 'atlasFront' in panels else [])):
        key = source[k] if k in source else 'front'
        a = views[k] if k in views else observed(k,key)
        codes,r = classify(a,views,cutoff)
        rec['views'][key] = r
        rows[key] = codes
        print(name,cohort,key,r['valid'],*[r[i] for i in ('unknown','corroborated','contradiction','mixed')],flush=True)
    file = cal/'support.npz'
    np.savez_compressed(file,**rows)
    rec['archive'] = sha(file)
    v,t = Rig(BASE/name/'clay.glb').parts['Skin']
    span = report['span']
    t = registration.head_triangles(v,t,span)
    ring = {k:panels[source[k]] for k in DENSE}
    def survey_when(pred):
        masks = {k:pred(rows[source[k]]) for k in DENSE}
        return survey(v,t,span,ring,confirmed=masks)
    rec['visible'] = survey_when(lambda c:c>0)
    rec['notContradicted'] = survey_when(lambda c:(c>0)&(c<3))
    rec['corroborated'] = survey_when(lambda c:c==2)
    save(HERE/name/(cohort+'-support.json'),rec)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        support(*arg.split('/'))
