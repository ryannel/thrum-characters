"""Describe capture cohorts, including the two experiments which change only depth."""
from common import HERE, CACHE, ROOT, read, save, sha, saved, np
from clay import registration
from clay.observations import shrink,rgb,DENSE
from turnaround import capture,inputs
import shutil
import sys


def new_source(name):
    row = read(HERE/'cases.json')[name]
    return ROOT/row['atlas'],ROOT/row['fields'],ROOT/row['reference'],row


def paths(name,cohort):
    if cohort=='saved':
        return *saved(name), CACHE/name/'registered'
    folder = CACHE/name/cohort
    plate,fields,_,_ = new_source(name)
    if cohort in ('same','solo'):
        _,plate,fields = saved(name)
    return folder/'input',plate,fields,folder/'registered'


def depth_file(name,cohort,fields):
    if cohort in ('same','repeat','wide','wide-repeat'):
        return CACHE/'captures'/cohort/name/'depth.png'
    return fields/'depth.png'


def override(name,cohort,source,target,atlas):
    doc = read(source/'source.json')
    file = depth_file(name,cohort,None)
    capture.check(file,'depth',capture.plate(atlas))
    sheet = rgb(file)
    review = read(atlas/'review.json')
    if list(sheet.shape[1::-1])!=review['size']:
        raise ValueError('Different depth dimensions')
    doc['inputs']['depth'] = sha(file)
    for part in ('fit','test'):
        with np.load(source/(part+'.npz')) as archive:
            data = dict(archive)
        for key,row in zip(DENSE,review['cells'],strict=True):
            if key+'_depth' in data:
                l,t,r,b = row['crop']
                data[key+'_depth'] = shrink(sheet[t:b,l:r])
        np.savez(target/(part+'.npz'),**data)
        doc[part] = sha(target/(part+'.npz'))
    return doc


def stage(name,cohort):
    folder,atlas,fields,cal = paths(name,cohort)
    old = saved(name)[0]
    meta = read(old/'source.json')
    if cohort!='saved':
        folder.mkdir(parents=True,exist_ok=True)
        if cohort=='direct':
            _,_,ref,row = new_source(name)
            inputs.pack(ROOT/'sources'/name/'front.png',meta['recipe'],atlas,fields,folder,
                        row['review'],reference=ref,legacy=row['previous'])
        elif cohort=='solo':
            # Only the historical sheet and its maps. Match the single-image
            # path's original portrait landmarks and occlusion prior exactly.
            # The colour restriction follows the sheet into this cohort.
            direct = paths(name,'direct')[0]
            close = read(direct/'source.json')
            rec = dict(meta)
            rec.pop('portrait')
            for key in ('identity','jawConfidence','growth'):
                rec[key] = close[key]
            for file in ('fit.npz','test.npz'):
                shutil.copyfile(old/file,folder/file)
            shutil.copyfile(direct/'identity.npy',folder/'identity.npy')
            save(folder/'source.json',rec)
        elif cohort in ('wide','wide-repeat'):
            source = paths(name,'direct')[0]
            rec = override(name,cohort,source,folder,atlas)
            shutil.copyfile(source/'identity.npy',folder/'identity.npy')
            save(folder/'source.json',rec)
        else:
            source = old if cohort=='same' else paths(name,'direct')[0]
            if cohort in ('same','repeat'):
                rec = override(name,cohort,source,folder,atlas)
            elif cohort=='alternative':
                rec = read(source/'source.json')
                for file in ('fit.npz','test.npz'):
                    shutil.copyfile(source/file,folder/file)
            else:
                raise ValueError('Unknown cohort')
            # Matched across-capture comparisons use the same supplementary
            # portrait maps, raw features and occlusion prior from study 75.
            rec.pop('identity',None)
            for k in ('portrait','jawConfidence','growth'):
                rec[k] = meta[k]
            shutil.copyfile(old/'portrait.npz',folder/'portrait.npz')
            save(folder/'source.json',rec)
    doc = registration.prepare(folder,cal)
    if cohort in ('wide','wide-repeat'):
        old = read(HERE/name/'direct/cameras.json')
        if (doc['reference']!=old['reference'] or doc['review']!=old['review'] or
                any(v['pose']!=old['views'][k]['pose'] for k,v in doc['views'].items()) or
                {**doc['inputs'],'depth':old['inputs']['depth']}!=old['inputs']):
            raise ValueError('Expected only the depth values to change')
    dest = HERE/name if cohort=='saved' else HERE/name/cohort
    save(dest/'cameras.json',doc)
    save(dest/'packed.json',read(folder/'source.json'))
    print(name,cohort,doc['inputs']['depth'],flush=True)
    for k,r in doc['views'].items():
        print(k,np.round(r['pose'],2),np.round(r['fieldIoU'],3),round(r['calibration']['held']['median'],2),flush=True)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        stage(*arg.split('/'))
