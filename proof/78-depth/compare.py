"""Full, source-centred comparison. A candidate is only an imported GLB."""
import argparse
import json
import cv2
from common import HERE, CACHE, ROOT, BASE, read, save, sha, np
from data import paths
from fields import native
from experiment import SOURCES, FREEZE, CORE, CHECKED, verify, cohort, dest
from clay import score,registration
from depth.rays import digest
from depth.evaluate import summarize
from turnaround.fields import measurement

MAIN = ('front','atlasFront','left','rear','right')
BANDS = ('depth','local','fine')
CLASSES = ('unclassified','oneView','corroborated','contradiction','mixed')


def scheduled(name,*,checked=False):
    """Use old AND replacement targets for the capture comparisons."""
    roster = ['legacy','disabled',*CORE,'alternative','direct','solo']
    for k in ('same','repeat'):
        if k in SOURCES[name]:
            roster.append(k)
    pairs = dict(saved=roster,alternative=['ten','alternative'],solo=['solo','direct'],
                 direct=['solo','directOff','directFour','direct','ten','alternative'])
    if 'same' in roster:
        pairs['same'] = ['ten','same']
    if 'repeat' in roster:
        pairs['alternative'].append('repeat')
        pairs['repeat'] = ['alternative','repeat']
    if checked:
        return {k:[m+CHECKED for m in methods if m not in ('legacy','disabled')]
                for k,methods in pairs.items()}
    return pairs


def check_export(name,method):
    file = dest(name,method)
    if method in ('legacy','disabled'):
        expected = read(HERE/name/(method+'-trace.json'))['sha256']
        if method=='legacy' and expected!=sha(BASE/name/'clay.glb'):
            raise ValueError('Different baseline')
    else:
        card = read(HERE/name/'fits'/(method+'.json'))
        if card['design']!=sha(FREEZE) or card['source']!=cohort(method):
            raise ValueError('Different fit plan')
        if method.endswith(CHECKED):
            seal = HERE/'inserts.json'
            orig = method.removesuffix(CHECKED)
            if (card['extension']!=sha(seal) or card['fit']['parent']!=sha(check_export(name,orig))
                    or not card['fit']['after']['clear'] or card['fit']['published']):
                raise ValueError('Different input or uncleared insert')
        expected = card['fit']['sha256']
    if sha(file)!=expected:
        raise ValueError('Wrong export '+str(file))
    return file


def score_file(name,target,method):
    return HERE/name/'scores'/target/(method+'.json')


def surfaces(name,target,method,key):
    return HERE/name/'rays'/target/method/(key+'.npz')


def archive(name,target,method,key):
    """Private, floating-point, unreprojected depth and signed errors."""
    if method.endswith(CHECKED):
        return (target,method.removesuffix(CHECKED)) in (('saved','ten'),('direct','direct'))
    return ((target=='saved' and (method in ('legacy','four','ten','alternative','direct')
            or (key in MAIN and method in ('off','disabled','ring','poles'))))
            or (target=='direct' and method in ('solo','direct','directFour'))
            or (target in ('alternative','solo') and method==target))


def lift(codes,shape):
    # Voronoi support of packed pixel centres on the native raster. No
    # measured value or validity bit is resampled by this diagnostic.
    p = np.zeros(shape,'uint8')
    coarse = codes.repeat(4,0).repeat(4,1)
    p[:coarse.shape[0],:coarse.shape[1]] = coarse[:p.shape[0],:p.shape[1]]
    return p


def groups(field,valid,code,tol):
    data = {}
    for i,k in enumerate(CLASSES):
        m = (code==i)&valid
        if not m.any():
            data[k] = dict(valid=0)
            continue
        r = summarize(field,m,tol,components=False)
        data[k] = {k:r[k] for k in ('valid','missing','agreeing','within','coverage','median','p95','coveredP95')}
    assert sum(r['valid'] for r in data.values())==int(valid.sum())
    return data


def pack(file,view,hit,z,fields):
    # Store every visible GLB sample, also beyond the source silhouette.
    # A NaN represents an unsupported measurement, never zero error.
    # Include the target and scalar sign convention for independent use.
    file.parent.mkdir(exist_ok=True,parents=True)
    cam = view.camera
    cut = np.where(hit>=0,z,np.nan).astype('f')
    source = np.where(view.valid,view.z,np.nan).astype('f')
    np.savez(file,renderedMm=cut,sourceMm=source,signedMm=fields['depth'],
             localMm=fields['local'],fineMm=fields['fine'],R=cam.R,scale=cam.scale,
             offset=cam.offset,sign='positive = exported surface closer to camera')
    return dict(file=str(file.relative_to(HERE)),sha256=sha(file))


def report_line(name,target,k,label,result):
    r = result['depth']
    print(name,target,k,label,'valid',r['valid'],'covered',r['covered'],'median',r['median'],
          'p95',r['p95'],'pass fractions',*[round(result[q]['within'],6) for q in BANDS],flush=True)


def evaluate(name,target,methods,*,resume=True):
    _,_,_,cal = paths(name,target)
    folder = native(name,target)
    record = read(folder/'registration.json')
    frozen = read(FREEZE)['design']
    seal = frozen['sources'][name][target]
    if (sha(folder/'registration.json')!=seal['native'] or record['calibration']!=seal['calibration']
            or sha(cal/'cameras.json')!=seal['calibration'] or sha(cal/'support.npz')!=seal['support']):
        raise ValueError('Changed native reference data')
    limits = read(HERE/'tolerances.json')['limits']
    fixture = score.Fixture.load(cal,read(cal/'cameras.json'))
    results = {}
    script = sha(HERE/'compare.py')
    scratch = CACHE/name/'checked'/target
    scratch.mkdir(parents=True,exist_ok=True)
    for k in methods:
        file = check_export(name,k)
        results[k] = dict(design=sha(FREEZE),calibration=seal['calibration'],evidence=seal['native'],
                          support=seal['support'],limits=limits,fit=cohort(k),target=target,
                          glb=sha(file),published=False,views={})
    with np.load(cal/'support.npz',allow_pickle=False) as data:
        classes = dict(data)
    for key in sorted(record['views'],key=lambda x:MAIN.index(x) if x in MAIN else 9):
        view = measurement(folder,key,record,normals=True)
        with np.load(folder/(key+'.npz'),allow_pickle=False) as file:
            domain = file['domain']
        assert digest(domain)==record['views'][key]['source']
        windows = score.windows(view,fixture,domain)
        code = lift(classes[key],view.z.shape)
        for label in methods:
            partial = scratch/(label+'-'+key+'.json')
            rays = surfaces(name,target,label,key)
            keep = archive(name,target,label,key)
            run = results[label]
            prior = read(partial) if resume and partial.is_file() else {}
            if (prior.get('design')==run['design'] and prior.get('glb')==run['glb']
                    and prior.get('script')==script
                    and (not keep or (rays.is_file() and sha(rays)==prior['score']['archive']['sha256']))):
                result = prior['score']
            else:
                geometry = fixture.geometry(dest(name,label))
                result,fields,hit,z = score.measure(view,geometry,domain,windows,limits,fixture.span)
                result['renderedDigest'] = digest(np.where(hit>=0,z,np.nan))
                result['byEvidence'] = {k:groups(field,view.valid,code,result[k]['tolerance'])
                                        for k,field in fields.items()}
                if keep:
                    result['archive'] = pack(rays,view,hit,z,fields)
                save(partial,dict(design=run['design'],glb=run['glb'],score=result,script=script))
                del fields,hit,z,geometry
            report_line(name,target,key,label,result)
            run['views'][key] = result
        del code,windows,view
    for label,run in results.items():
        run['acceptance'] = score.certify(run['views'])
        out = score_file(name,target,label)
        out.parent.mkdir(exist_ok=True,parents=True)
        out.write_text(json.dumps(run,separators=(',',':'),allow_nan=False)+'\n')
        print(name,target,label,run['acceptance'],sha(out),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks',nargs='+',help='person, person/target, or person/target/candidate')
    parser.add_argument('--fresh',action='store_true')
    parser.add_argument('--checked',action='store_true',help='Run the separate insert experiment')
    args = parser.parse_args()
    verify()
    for arg in args.tasks:
        subject,_,what = arg.partition('/')
        sheet,_,method = what.partition('/')
        pairs = scheduled(subject,checked=args.checked)
        if sheet and sheet not in pairs:
            parser.error('Unscheduled target')
        for frame,group in pairs.items():
            if sheet and frame!=sheet:
                continue
            selected = method.split(',') if method else group
            if not set(selected).issubset(group):
                parser.error('Unscheduled comparison')
            evaluate(subject,frame,selected,resume=not args.fresh)
